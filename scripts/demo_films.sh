#!/bin/bash
# Films that may be shown in public: only our own render, no picture of the broadcast, the measured road as a drawing. demo_films.sh moment:<race>_<id> | lap:<race> | feed:<race> | broadcast:<race> ...
# A moment: high behind the car, the driver's view inset. Folder: DEMO, or public/ beside the other films. scripts/film_list.py writes what each film was made from.
R=$(cd "$(dirname "$0")/.." && pwd); cd $R; S=$(python3 -m ghostgrid.local data)/scene; O=${DEMO:-$(python3 -m ghostgrid.local films)/public}; mkdir -p $O; export OMP_NUM_THREADS=1
credit() {                                                 # race, film, finished film: who made it, and whose map the town is from
  c="Unofficial. Positions measured by ghostgrid."; [ $1 = azerbaijan ] && c="$c Town © OpenStreetMap contributors."
  ffmpeg -v error -y -i $2 -vf "drawtext=text='$c':fontsize=17:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=6:x=w-tw-32:y=32" -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart ${3%.mp4}.part.mp4 && mv ${3%.mp4}.part.mp4 $3
}
for x in "$@"; do IFS=: read what n <<<"$x"
  # lap 1 from the circuit's own trackside cameras, cut like the international feed (web/feed_<race>.json); up to two seconds after the last car's lap
  if [ $what = feed ]; then to=$(python3 -c "import json; print(max(json.load(open('$S/$n/cars.json'))['end'])+2)")
    python3 scripts/ac_film.py $n film $S/demo_feed_$n.mp4 -4 $to --log --drawn --cuts web/feed_$n.json && credit $n $S/demo_feed_$n.mp4 $O/lap1_${n}_trackside.mp4 && echo DONE $x; continue; fi
  # lap 1 from the places, directions and zooms of the broadcast's own cameras, solved from its pictures (web/broadcast_<race>.json): start to end of the same 15 shots
  if [ $what = broadcast ]; then
    python3 scripts/ac_film.py $n film $S/demo_broadcast_$n.mp4 -4 ${TO:-86} --log --drawn --cuts web/broadcast_$n.json && credit $n $S/demo_broadcast_$n.mp4 $O/lap1_${n}_broadcast.mp4 && echo DONE $x; continue; fi
  if [ $what = lap ]; then python3 scripts/ac_film.py $n film $S/demo_lap1_$n.mp4 --log --drawn && credit $n $S/demo_lap1_$n.mp4 $O/lap1_$n.mp4 && echo DONE $x; continue; fi
  IFS=$'\t' read k t0 t1 race to say <<<$(python3 -c "
import json
M=json.load(open('data/moments.json'))['moments']
i=[m['race']+'_'+m['id'] for m in M].index('$n'); m=M[i]
print(m['car'],m['t_s'][0],m['t_s'][1],m['race'],'%02d_%s_%s'%(i+1,m['race'],m['id'][2:]),m['what'].replace(':',' -').replace(',','\\\\,').replace(\"'\",'’'),sep='\t')")
  for v in above real; do python3 scripts/ac_film.py $n $v $k $S/demo_${v}_$n.mp4 $t0 $t1 --log --drawn || continue 2; done
  credit="Unofficial. Positions measured by ghostgrid\\, drawn in Assetto Corsa. See-through car - place not known at that moment."
  [ $race = azerbaijan ] && credit="$credit Town © OpenStreetMap contributors."
  t="fontcolor=white:box=1:boxcolor=black@0.6"
  ffmpeg -v error -y -i $S/demo_above_$n.mp4 -i $S/demo_real_$n.mp4 -filter_complex "[1:v]scale=640:360:flags=lanczos,drawtext=text='$k':fontsize=22:$t:boxborderw=6:x=12:y=12,pad=646:366:3:3:color=white@0.9[b];[0:v][b]overlay=W-w-28:28,drawtext=text='$say':fontsize=28:$t:boxborderw=10:x=32:y=32,drawtext=text='$credit':fontsize=17:$t:boxborderw=6:x=32:y=h-40" \
    -an -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart $S/demo_$n.mp4 && mv $S/demo_$n.mp4 $O/moment_$to.mp4 && echo DONE $x
done
date; echo ALLDONE
