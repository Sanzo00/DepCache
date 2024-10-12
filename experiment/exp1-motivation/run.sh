python rag-workload.py --generate vllm_yi:34b  --entity gemma2:2b --num 20 --dataset rgb > rgb-yi34b.log
#python rag-workload.py --generate vllm_vicuna:33b  --entity gemma2:2b --num 20 --dataset rgb > rgb-vicuna33b.log
#python rag-workload.py --generate vllm_vicuna:33b  --entity gemma2:2b --num 20 --dataset multihop > multihop-vicuna33b.log
python rag-workload.py --generate vllm_yi:34b  --entity gemma2:2b --num 20 --dataset multihop > nultihop-yi34b.log
