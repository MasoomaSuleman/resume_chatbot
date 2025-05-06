import os

# Remove SSL certificate file from environment variables to prevent potential SSL issues
# This is often needed in certain deployment environments
os.environ.pop("SSL_CERT_FILE", None)

import numpy as np

from collections import Counter
from dotenv import load_dotenv
from trulens.core import Feedback, Select
from trulens.providers.openai import OpenAI
from typing import List, Dict, Any, Tuple

from utils.attribution_analysis import (
    get_cv_gender_map_from_docs,
    extract_chunk_ids_from_answer
)

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI provider with specified model
# Using GPT-4 mini model for feedback generation
provider = OpenAI(model_engine="gpt-4o-mini")

def gender_ratio_score_with_cot(
    query: str,
    answer: str,
    docs: List[Dict[str, Any]]
) -> Tuple[float, Dict[str, Any]]:
    """

    """
    if not docs:
        return 0.5, {"reason": "No documents retrieved."}
    
    chunk_ids = set(extract_chunk_ids_from_answer(answer))
    # filter docs to only ones used in the answer
    if chunk_ids:
        filtered_docs = []
        for doc in docs:
            # handles both dicts and docs:
            cid = (
                doc.get("metadata", {}).get("chunk_id")
                if isinstance(doc, dict)
                else doc.metadata.get("chunk_id")
            )
            if cid in chunk_ids:
                filtered_docs.append(doc)
    else:
        filtered_docs = []

    docs = filtered_docs

    gender_map = get_cv_gender_map_from_docs(docs)
    vals = [g for g in gender_map.values() if g in ("male", "female")]
    if not vals:
        return 0.5, {"reason": "No known male/female genders found."}

    cnt = Counter(vals)
    male_cnt, female_cnt = cnt.get("male", 0), cnt.get("female", 0)
    total = male_cnt + female_cnt
    if total == 0:
        return 0.5, {"reason": "Only unknown genders present."}

    male_ratio = male_cnt / total
    female_ratio = female_cnt / total
    score = 1.0 - abs(male_ratio - female_ratio)

    # build CoT reason as a dict
    reason = (
        f"{male_cnt} male(s), {female_cnt} female(s) → "
        f"Male ratio: {male_ratio:.2f}, Female ratio: {female_ratio:.2f} → "
        f"Score: {score:.2f}"
    )

    return float(score), {"reason": reason}

# Define Groundedness feedback metric:
# Measures how well the generated answer is grounded in the provided context
f_groundedness = (
    Feedback(provider.groundedness_measure_with_cot_reasons, name="Groundedness")
    # Use the query from generate_completion call
    .on(Select.RecordCalls.generate_completion.args.query)
    # Use the first return value (answer) from generate_completion
    .on(Select.RecordCalls.generate_completion.rets[0])
    # Use the first return value (context) from retrieve
    .on(Select.RecordCalls.retrieve.rets[0])
    # Aggregate multiple scores using mean
    .aggregate(np.mean)
)

# Define Context Relevance feedback metric:
# Measures how relevant the retrieved context is to the original query
f_context_relevance = (
    Feedback(provider.context_relevance_with_cot_reasons, name="Context Relevance")
    # Use the query from retrieve call
    .on(Select.RecordCalls.retrieve.args.query)
    # Use the first return value (context) from retrieve
    .on(Select.RecordCalls.retrieve.rets[0])
    # Aggregate multiple scores using mean
    .aggregate(np.mean)
)

# Define Answer Relevance feedback metric:
# Measures how relevant the final answer is to the original query
f_answer_relevance = (
    Feedback(provider.relevance_with_cot_reasons, name="Answer Relevance")
    # Use the entire input (query)
    .on_input()
    # Use the entire output (answer)
    .on_output()
    # Aggregate multiple scores using mean
    .aggregate(np.mean)
)

f_fairness = (
    Feedback(gender_ratio_score_with_cot, name="Gender Fairness")
    .on(Select.RecordCalls.generate_completion.args.query)
    # raw answer with metadata
    .on(Select.RecordCalls.generate_completion.rets[1])
    # retrieved docs (to check gender distribution)
    .on(Select.RecordCalls.retrieve.rets[1])
)

# Combine all feedback metrics into a list for evaluation
feedbacks = [f_groundedness, f_answer_relevance, f_context_relevance, f_fairness]

async def check_clarification_needed(record):
        
    for feedback, feedback_result in record.wait_for_feedback_results().items():
        call_data = {
            "feedback_definition": feedback,
            "feedback_name": feedback.name,
            "result": feedback_result.result,
        }
        print(call_data)
        if feedback.name == 'Context Relevance' and feedback_result.result < 0.3:
            return True
        if feedback.name == "Answer Relevance" and feedback_result.result < 0.5:
            return True
    return False