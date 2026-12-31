#!/bin/bash
# All films in Assetto Corsa. ac_films.sh side:<scene>:<CAR> | lap:<scene> | moment:<race>_<id> (data/moments.json) ...   Films are not kept in the repository (the game's models, F1 TV's pictures: private use).
R=$(cd "$(dirname "$0")/.." && pwd); cd $R; S=$(python3 -m ghostgrid.local data)/scene; O=${FILMS:-$(python3 -m ghostgrid.local films)}; export OMP_NUM_THREADS=1
keep() { [ -s $2 ] && [ ! -e ${2%.mp4}_threejs.mp4 ] && mv $2 ${2%.mp4}_threejs.mp4; mv $1 $2; }      # the last film of the old renderer stays beside the new one
for x in "$@"; do IFS=: read what n k <<<"$x"
  if [ $what = lap ]; then python3 scripts/ac_film.py $n film $S/ac_lap1_$n.mp4 --log && keep $S/ac_lap1_$n.mp4 $O/lap1_$n.mp4 && echo DONE $x; continue; fi
  t0=0; t1=80; to=$O/side_by_side_${n}_$k.mp4; say=""; scene=$n
  if [ $what = moment ]; then
    IFS=$'\t' read k t0 t1 n to say <<<$(python3 -c "
import json
M=json.load(open('data/moments.json'))['moments']
i=[m['race']+'_'+m['id'] for m in M].index('$n'); m=M[i]
print(m['car'],m['t_s'][0],m['t_s'][1],m['race'],'%02d_%s_%s'%(i+1,m['race'],m['id'][2:]),m['what'].replace(':',' -').replace(',','\\\\,').replace(\"'\",'’'),sep='\t')"); to=$O/moment_$to.mp4
  fi
  python3 scripts/ac_film.py $scene real $k $S/ac_real_${scene}_$k.mp4 $t0 $t1 --log || continue
  # the video's clock wanders: every picture gets the table's time, not only the first
  read a e v <<<$(python3 -c "
import sys; sys.path.insert(0,'$R')
import numpy as np
from ghostgrid.circuits import Circuit
c=Circuit('$n'); t0=float($t0); T=np.arange(0,$t1-t0+5,1.); L=[float(c.late('$k',max(t0+t,0))) for t in T]
a=(round(float(c.frame('$k',t0-L[0])))+.5)/50
y=[l-L[0] for l in L]
print('%.3f'%a, '+'.join('between(T,%g,%g)*(%.4f+(T-%g)*%.6f)'%(p,q-1e-4,u,p,(v-u)/(q-p)) for p,q,u,v in zip(T,T[1:],y,y[1:])), c.video/'$k.mp4')")
  w="fontsize=30:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=(w-tw)/2:y=16"
  ffmpeg -v error -y -ss $a -t $(python3 -c "print($t1-($t0))") -i "$v" -i $S/ac_real_${scene}_$k.mp4 -filter_complex "[0:v]setpts='PTS+($e)/TB',fps=50,scale=1280:720,drawtext=text='$k  real video':$w[a];[1:v]scale=1280:720:flags=lanczos,drawtext=text='Assetto Corsa, from the measured positions':$w[b];[a][b]hstack${say:+,drawtext=text='$say':fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=(w-tw)/2:y=h-46}" \
    -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart $S/ac_side_${scene}_$k.mp4 && { [ $what = side ] && keep $S/ac_side_${scene}_$k.mp4 $to || mv $S/ac_side_${scene}_$k.mp4 $to; } && echo DONE $x
done
date; echo ALLDONE
