#!/bin/bash
# A minute and a half out of the public films (scripts/demo_films.sh): demo_reel.sh <folder with them>  ->  reel.mp4 there
cd "$1" || exit 1
clips="lap1_austria:5:9 moment_08_austria_ver_takes_second:4:10 moment_10_austria_pia_lec_contact:4:9 lap1_monaco:5:9 moment_04_monaco_restart:3:9 moment_05_monaco_sai_collisions:2:13 lap1_azerbaijan:4:9 moment_12_azerbaijan_col_gas_nor:7:11 moment_14_azerbaijan_pia_lockup:9:12"
in=(); f=""; n=0
for c in $clips; do IFS=: read film a len <<<"$c"
  [ -s $film.mp4 ] || { echo "missing $film.mp4"; exit 1; }
  in+=(-ss $a -t $len -i $film.mp4); f="$f[$n:v]fps=50,scale=1920:1080,setsar=1,fade=t=in:d=0.25,fade=t=out:st=$(python3 -c "print($len-.25)"):d=0.25[v$n];"; n=$((n + 1))
done
ffmpeg -v error -y "${in[@]}" -filter_complex "$f$(for i in $(seq 0 $((n - 1))); do printf '[v%d]' $i; done)concat=n=$n:v=1:a=0[o]" -map "[o]" -c:v libx264 -preset medium -crf 21 -pix_fmt yuv420p -movflags +faststart reel_new.mp4 && mv reel_new.mp4 reel.mp4 && echo DONE reel
