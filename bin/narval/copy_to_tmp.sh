mkdir -p $SLURM_TMPDIR/datasets/

rsync -avhz --progress $HOME/projects/rrg-eugenium/DatasetsBelilovsky/imagenet_data/ILSVRC2012_img_train.tar $SLURM_TMPDIR/datasets/
rsync -avhz --progress $HOME/projects/rrg-eugenium/DatasetsBelilovsky/imagenet_data/ILSVRC2012_img_val.tar  $SLURM_TMPDIR/datasets/
rsync -avhz --progress $HOME/mae/bin/narval/extract.sh  $SLURM_TMPDIR/datasets/
cd $SLURM_TMPDIR/datasets

bash extract.sh

# mkdir -p $SLURM_TMPDIR/datasets/places
# rsync -avhz --progress $HOME/projects/def-eugenium/janson2/places2-mit-dataset.zip $SLURM_TMPDIR/datasets/places/


# unzip $SLURM_TMPDIR/datasets/places/places2-mit-dataset.zip -d $SLURM_TMPDIR/datasets/places/

mkdir -p $SLURM_TMPDIR/workspace/

rsync -avhz --progress $HOME/mae/* $SLURM_TMPDIR/workspace/

