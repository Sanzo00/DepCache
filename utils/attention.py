import torch
from dataclasses import dataclass
from typing import List, Tuple
from vllm import SamplingParams


@dataclass
class ForkjoinLogLikelihoods:
    preamble: torch.Tensor
    documents: torch.Tensor
    queries: torch.Tensor
    document_likelihood_mixing_weight: float = 1.0

    @property
    def branches(self) -> torch.Tensor:
        return self.queries + self.document_likelihood_mixing_weight * self.documents - self.preamble


def process_logprobs(logprobs):
    if logprobs is None:
        return None
    return [
        max(token_logprobs.values(), key=lambda x: x.logprob).logprob
        if token_logprobs else None for token_logprobs in logprobs
    ]


def compute_sequence_logprob(logprobs,
                             token_decode_temperature=1.0,
                             normalize_length=True):
    valid_logprobs = [lp for lp in logprobs if lp is not None]
    total = sum(lp / token_decode_temperature for lp in valid_logprobs)
    return total / len(valid_logprobs) if normalize_length else total


def compute_document_relevance(
        llm,
        tokenizer,
        documents: List[str],
        query: str,
        preamble: str,
        token_decode_temperature: float = 1.0,
        document_likelihood_mixing_weight: float = 1.0,
        forkjoin_temperature: float = 0.1) -> List[Tuple[int, float]]:
    document_log_likelihoods_list = []
    query_log_likelihoods_list = []

    sampling_params = SamplingParams(temperature=0, max_tokens=1, logprobs=20)

    preamble_outputs = llm.generate([preamble], sampling_params)
    preamble_output = preamble_outputs[0].outputs[0]
    preamble_logprobs = process_logprobs(preamble_output.logprobs)
    preamble_log_likelihood = compute_sequence_logprob(
        preamble_logprobs, token_decode_temperature)

    for doc in documents:
        # log P(d|p)
        doc_prompt = preamble + doc
        with torch.no_grad():
            doc_outputs = llm.generate([doc_prompt], sampling_params)
            doc_output = doc_outputs[0].outputs[0]
            doc_logprobs = process_logprobs(doc_output.logprobs)
            doc_log_likelihood = compute_sequence_logprob(
                doc_logprobs, token_decode_temperature)
        document_log_likelihoods_list.append(doc_log_likelihood)

        # log P(q|d,p)
        query_prompt = doc_prompt + "\n\nQuery: " + query + "\nAnswer:"
        with torch.no_grad():
            query_outputs = llm.generate([query_prompt], sampling_params)
            query_output = query_outputs[0].outputs[0]
            query_logprobs = process_logprobs(query_output.logprobs)
            query_log_likelihood = compute_sequence_logprob(
                query_logprobs, token_decode_temperature)
        query_log_likelihoods_list.append(query_log_likelihood)

    document_log_likelihoods = torch.tensor(document_log_likelihoods_list)
    query_log_likelihoods = torch.tensor(query_log_likelihoods_list)

    forkjoin_log_likelihoods = ForkjoinLogLikelihoods(
        preamble=torch.tensor(preamble_log_likelihood),
        documents=document_log_likelihoods,
        queries=query_log_likelihoods,
        document_likelihood_mixing_weight=document_likelihood_mixing_weight,
    )

    relevance_scores = forkjoin_log_likelihoods.branches
    relevance_probs = torch.softmax(relevance_scores / forkjoin_temperature,
                                    dim=0)

    return list(enumerate(relevance_probs.tolist()))


def calculate_and_print_relevance(
        llm,
        tokenizer,
        text_chunks: List[str],
        query: str,
        preamble: str,
        token_decode_temperature: float = 1.0,
        document_likelihood_mixing_weight: float = 1.0,
        forkjoin_temperature: float = 0.1):
    segments = []
    for chunk in text_chunks:
        chunk_segments = chunk.split(',')
        segments.extend(
            [segment.strip() for segment in chunk_segments if segment.strip()])

    relevance_scores = compute_document_relevance(
        llm, tokenizer, segments, query, preamble, token_decode_temperature,
        document_likelihood_mixing_weight, forkjoin_temperature)

    sorted_segments = sorted(zip(segments, relevance_scores),
                             key=lambda x: x[1][1],
                             reverse=True)

    for i, (segment, (_, score)) in enumerate(sorted_segments):
        print(f"Rank {i + 1}: Relevance Score: {score:.6e}")
        print(f"Segment: {segment}\n")

    return sorted_segments
