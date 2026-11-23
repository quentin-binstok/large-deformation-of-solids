first_file="$1"
second_file="$2"
python3 statepoint_errors.py $first_file $second_file --reference u=../results/PFEM3D_resultsLidDrivenRed/vlineVertLidDrivenCavity.txt --reference v=../results/PFEM3D_resultsLidDrivenRed/vlineHorizLidDrivenCavity.txt --reference-format pfem3 -n 1
