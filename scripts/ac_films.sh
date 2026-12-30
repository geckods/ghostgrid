#!/bin/bash
# All films in Assetto Corsa. ac_films.sh side:<scene>:<CAR> | lap:<scene> ...   Films are not kept in the repository (the game's models, F1 TV's pictures: private use).
R=$(cd "$(dirname "$0")/.." && pwd); S=/mnt/data/f1-ghost-pack/scene; O=${FILMS:-/home/hermes/tmp/f1-lapview}; cd $R; export OMP_NUM_THREADS=1
keep() { [ -s $2 ] && [ ! -e ${2%.mp4}_threejs.mp4 ] && mv $2 ${2%.mp4}_threejs.mp4; mv $1 $2; }      # the last film of the old renderer stays beside the new one
for x in "$@"; do IFS=: read what n k <<<"$x"
  if [ $what = lap ]; then python3 scripts/ac_film.py $n film $S/ac_lap1_$n.mp4 --log && keep $S/ac_lap1_$n.mp4 $O/lap1_$n.mp4 && echo DONE $x; continue; fi
  python3 scripts/ac_film.py $n real $k $S/ac_real_${n}_$k.mp4 0 80 --log || continue
  # the video's clock wanders: every picture gets the table's time, not only the first
  read a e v <<<$(python3 -c "
import sys; sys.path.insert(0,'$R')
import numpy as np
from f1ghost.circuits import Circuit
c=Circuit('$n'); T=np.arange(0,85,4.); L=[float(c.late('$k',t)) for t in T]
a=(round(float(c.frame('$k',-L[0])))+.5)/50
y=[l-L[0] for l in L]
print('%.3f'%a, '+'.join('between(T,%g,%g)*(%.4f+(T-%g)*%.6f)'%(p,q-1e-4,u,p,(v-u)/(q-p)) for p,q,u,v in zip(T,T[1:],y,y[1:])), c.video/'$k.mp4')")
  w="fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=(w-tw)/2:y=16"
  ffmpeg -v error -y -ss $a -t 80 -i "$v" -i $S/ac_real_${n}_$k.mp4 -filter_complex "[0:v]setpts='PTS+($e)/TB',fps=50,scale=1280:720,drawtext=text='$k  real video':$w[a];[1:v]scale=1280:720:flags=lanczos,drawtext=text='Assetto Corsa, from the measured positions':$w[b];[a][b]hstack" \
    -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart $S/ac_side_${n}_$k.mp4 && keep $S/ac_side_${n}_$k.mp4 $O/side_by_side_${n}_$k.mp4 && echo DONE $x
done
date; echo ALLDONE
