#!/bin/bash
name="$1"; smp="$2"; mapstr="$3"; esp="$4"
read -r -a map <<< "$mapstr"
echo; echo "################ $name  (esp: $esp)"
pkill -f qemu-system-x86_64 2>/dev/null; pkill -f tools/proxy.py 2>/dev/null; sleep 2
rm -f guest.log qemu.err
python3 tools/proxy.py > /dev/null 2>&1 &
sleep 1
qemu-system-x86_64 -machine q35 -m 2G -smp "$smp" -enable-kvm -cpu host \
  -bios /usr/share/ovmf/OVMF.fd -drive format=raw,file=fat:rw:"$esp" \
  -chardev socket,id=api,host=127.0.0.1,port=9001,server=on,wait=off \
  -device isa-serial,chardev=api,iobase=0x3e8,irq=5 \
  -serial file:guest.log 2> qemu.err &
qpid=$!
sleep 2
pinned=0
while read -r tid c1 c2; do
  if [ "$c1" = "CPU" ]; then
    idx=${c2%%/*}; cpu=${map[$idx]}
    if [ -n "$cpu" ] && taskset -cp "$cpu" "$tid" > /dev/null; then pinned=$((pinned+1)); fi
  fi
done < <(ps -L -o tid=,comm= -p "$qpid")
echo "pinned $pinned of $smp"
if [ "$pinned" -ne "$smp" ]; then echo "PIN FAILED"; pkill -f qemu-system-x86_64; pkill -f tools/proxy.py; exit 1; fi
sleep 20
python3 tools/bench7.py 60 0.3 "$smp"
pkill -f qemu-system-x86_64 2>/dev/null; pkill -f tools/proxy.py 2>/dev/null
exit 0
