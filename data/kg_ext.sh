num_instances=32
program_path="python /home/aix/rag-cache/data/kg_extract.py"

data="bio"
extract="rebel"

# 启动多个实例
for i in $(seq 1 $num_instances); do
  start=$(( (i - 1) * 6600 ))
  end=$(( i * 6600 ))
  device_id=$(( (i - 1) / 8 ))  # 计算设备ID
  echo "Starting instance $i with start=$start, end=$end, device=cuda:$device_id"
  $program_path --data $data --extract $extract --device cuda:$device_id --start $start --end $end &
done

wait
