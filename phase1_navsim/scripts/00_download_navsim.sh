#!/usr/bin/env bash
# Downloads maps, navtrain (trainval logs + navtrain sensors) and navtest into
# $OPENSCENE_DATA_ROOT and arranges NAVSIM's layout. About 680 GB.
# Differs from NAVSIM's own scripts in one way: deletes with rm -rf, so the
# job never stops at a "remove write-protected file?" prompt (see DEVLOG).
set -e
cd "$OPENSCENE_DATA_ROOT"
D=$NAVSIM_DEVKIT_ROOT/download

bash $D/download_maps.sh < /dev/null

OS=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main
wget -nv $OS/openscene-v1.1/openscene_metadata_trainval.tgz
tar -xzf openscene_metadata_trainval.tgz && rm -f openscene_metadata_trainval.tgz
mv openscene-v1.1/meta_datas trainval_navsim_logs && rm -rf openscene-v1.1

mkdir -p trainval_sensor_blobs/trainval
for kind in current history; do
  for split in $(seq 1 32); do
    echo "=== navtrain_${kind}_${split} $(date)"
    wget -nv $OS/navsim/navtrain_${kind}_${split}.tgz
    tar -xzf navtrain_${kind}_${split}.tgz && rm -f navtrain_${kind}_${split}.tgz
    rsync -r navtrain_${kind}_${split}/* trainval_sensor_blobs/trainval
    rm -rf navtrain_${kind}_${split}
  done
done

bash $D/download_test.sh < /dev/null

# NAVSIM layout: navsim_logs/{trainval,test}, sensor_blobs/{trainval,test}
mkdir -p navsim_logs sensor_blobs
mv trainval_navsim_logs/trainval navsim_logs/trainval
mv test_navsim_logs/test navsim_logs/test
mv trainval_sensor_blobs/trainval sensor_blobs/trainval
mv test_sensor_blobs/test sensor_blobs/test
rmdir trainval_navsim_logs test_navsim_logs trainval_sensor_blobs test_sensor_blobs
echo "=== ALL DONE $(date)"
