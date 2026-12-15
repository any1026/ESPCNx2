"""Most divergent proposals in the pre-existing 32x32 tripod ROI. No HR used for selection."""
from couple import *
from PIL import Image
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    def read(p):return torch.from_numpy(np.array(Image.open(BASE/'camera'/p),dtype=np.float32))[None,None]/255
    x=read('input.png');model=Front().cpu();c=pixel_confidence(x)
    z,b=model.feature(x,c)
    net=Refiner('coupled')
    net.load_state_dict(torch.load(netfile(100,'coupled'),map_location='cpu',weights_only=True))
    pred,mu,ac,vals,w=net(z,b,c)
    local=(vals[1]-vals[2]).square().mean(1)[0,160:176,136:152]
    u=int(local.argmax());y=160+u//16;x=136+u%16
    before=F.pixel_unshuffle(read('reference.png'),2)
    def cell(t):return [round(v,4) for v in (t[0,:,y,x]*255).tolist()]
    d={'location_hr':[2*x,2*y],'chosen_by':'largest mean square separation within fixed tripod ROI, not by HR quality','B':cell(b),'base':cell(b+mu),'first':cell(b+mu+vals[1]),'second':cell(b+mu+vals[2]),'blend':cell(pred),'weights':w[0,:,y,x].tolist(),'truth':cell(before)}
    print(d)
    (OUT/'tripod.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':run()
