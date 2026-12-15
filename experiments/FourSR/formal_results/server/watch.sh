#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
exec 8>watch.lock
flock -n 8 || exit 73
echo $$ > watch.pid
for attempt in 1 2 3; do
  echo "$(date -Is) attempt $attempt"
  bash job.sh && exit 0
  rc=$?
  [[ $rc != 73 ]] || exit 73
  sleep 15
done
echo "$(date -Is) three attempts failed, inspect job.log" | tee status
exit 1
