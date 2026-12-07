#!/usr/bin/env bash
# Runs ON the gpu box (sent by session manager): artifacts from the bucket, images built here, the stack up,
# the collection restored from its snapshot, then wait until the query service answers ready.
# usage: bootstrap.sh <artifacts bucket>
set -euo pipefail
BUCKET="$1"
SP=/opt/sp
COMPOSE="docker compose -f $SP/src/deploy/compose/box.yml"
mkdir -p "$SP/src"
aws s3 sync "s3://$BUCKET/" "$SP/" --only-show-errors
tar -xzf "$SP/src.tgz" -C "$SP/src"
# stop here if containers cannot see the gpu
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi --query-gpu=name --format=csv,noheader
# every wait has a limit: a container that died prints its logs and stops the bootstrap
wait_for() {  # wait_for <url> <tries> <service>
  for _ in $(seq "$2"); do curl -sf "$1" > /dev/null && return 0; sleep 5; done
  $COMPOSE ps -a; $COMPOSE logs --tail 40 "$3"; echo "$3 never became ready"; exit 1
}
$COMPOSE up -d qdrant
wait_for http://127.0.0.1:6333/readyz 24 qdrant
SNAPSHOT=$(basename "$(ls "$SP"/snapshots/*.snapshot | head -1)")
curl -sf -X PUT http://127.0.0.1:6333/collections/chunks_esci_ranker_ft/snapshots/recover   -H 'Content-Type: application/json' -d "{\"location\": \"file:///qdrant/snapshots/$SNAPSHOT\"}"
$COMPOSE up -d --build relevance query
wait_for http://127.0.0.1:8010/readyz 120 query
echo "query ready"
