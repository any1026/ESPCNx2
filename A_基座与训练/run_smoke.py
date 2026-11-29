"""Exercise the pinned model and fixed-batch checkpoint continuation locally."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import mse_loss


ROOT = Path(__file__).resolve().parent
MODEL_SHA256 = '02edbd87555c4a99136572cc03e27a3b73ecef09127fb00c8ac2e3ac1f6c289c'


def load_y(suffix, device):
    images = []
    for source in ('photo01', 'photo02'):
        with Image.open(ROOT / '输入' / f'{source}_{suffix}.png') as image:
            images.append(np.asarray(image.convert('YCbCr').getchannel(0), dtype=np.float32) / 255)
    return torch.from_numpy(np.stack(images)[:, None]).to(device)


def step(model, optimizer, lr, hr):
    optimizer.zero_grad(set_to_none=True)
    prediction = model(lr)
    if prediction.shape != hr.shape:
        raise ValueError(f'Output {tuple(prediction.shape)} does not match target {tuple(hr.shape)}')
    loss = mse_loss(prediction, hr)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss')
    loss.backward()
    optimizer.step()
    return loss.item()


def run(device, output):
    source = ROOT / '上游' / 'model.py'
    if sha256(source.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError('The bundled baseline differs from the pinned upstream model')
    from 上游.model import Net

    torch.set_num_threads(2)
    torch.manual_seed(100)
    lr, hr = load_y('lr', device), load_y('hr', device)
    model = Net(2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = [step(model, optimizer, lr, hr) for _ in range(24)]
    if losses[-1] >= losses[0]:
        raise ValueError('Fixed-batch reconstruction loss did not decrease')

    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'fixed_batch.pt'
    temporary_checkpoint = checkpoint.with_suffix('.tmp')
    torch.save({'model': model.state_dict(), 'adam': optimizer.state_dict(), 'step': 24},
               temporary_checkpoint)
    temporary_checkpoint.replace(checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    resumed = Net(2).to(device)
    resumed.load_state_dict(saved['model'])
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=0.001)
    resumed_optimizer.load_state_dict(saved['adam'])
    with torch.no_grad():
        torch.testing.assert_close(resumed(lr), model(lr), rtol=0, atol=0)
    expected = step(model, optimizer, lr, hr)
    actual = step(resumed, resumed_optimizer, lr, hr)
    if abs(expected - actual) > 1e-7:
        raise ValueError('Resumed loss differs from uninterrupted loss')
    for left, right in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-7)
    result = dict(status='passed', device=str(device), torch=str(torch.__version__),
                  model_sha256=MODEL_SHA256, parameters=sum(p.numel() for p in model.parameters()),
                  input_shape=list(lr.shape), output_shape=list(hr.shape), mse_first=losses[0],
                  mse_last=losses[-1], reloaded_prediction_equal=True,
                  continued_step=saved['step']+1, continued_step_mse_difference=abs(expected-actual),
                  scope='Startup only: a fixed photo batch and model/Adam reload.')
    (output / 'smoke.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, default=ROOT / '输出')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    if args.device == 'cuda':
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    run(torch.device(args.device), args.output)
