import os

# Remove SSL certificate file from environment variables to prevent potential SSL issues
# This is often needed in certain deployment environments
os.environ.pop("SSL_CERT_FILE", None)

import numpy as np
from dotenv import load_dotenv
from trulens.core import Feedback, Select
from trulens.providers.openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI provider with specified model
# Using GPT-4 mini model for feedback generation
provider = OpenAI(model_engine="gpt-4o-mini")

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

# Combine all feedback metrics into a list for evaluation
feedbacks = [f_groundedness, f_answer_relevance, f_context_relevance]

async def check_clarification_needed(record):
        
    for feedback, feedback_result in record.wait_for_feedback_results().items():
        call_data = {
            "feedback_definition": feedback,
            "feedback_name": feedback.name,
            "result": feedback_result.result,
        }
        print(call_data)
        if feedback.name == 'Context Relevance' and feedback_result.result < 0.5:
            return True
        if feedback.name == "Answer Relevance" and feedback_result.result < 0.5:
            return True
    return False