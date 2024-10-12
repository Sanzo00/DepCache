
> hybrid rag workload analysis

```bash
# TODO (sanzo): need start ollama server first, because vllm will occupay the whole free gpu memory
python rag_workload.py --generate vllm_llama2:13b --dataset rgb --vector_topk 5 --vllm_memory 0.65

python rag_workload.py --generate vllm_yi:34b --dataset rgb --vector_topk 5 --vllm_memory 0.8
```




