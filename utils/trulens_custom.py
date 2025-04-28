import os
import numpy as np
from trulens.core import Feedback
from trulens.core import Select
from trulens.providers.openai import OpenAI as OpenAIProvider
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI provider
provider = OpenAIProvider(model_engine="gpt-4o-mini")

# Define Groundedness Feedback
f_groundedness = (
    Feedback(
        provider.groundedness_measure_with_cot_reasons, name="Groundedness"
    )
    .on_input()
    .on_output()
    .aggregate(lambda x: np.mean(x))
)

# Define Answer Relevance Feedback
f_answer_relevance = (
    Feedback(
        provider.relevance_with_cot_reasons, name="Answer Relevance"
    )
    .on_input()
    .on_output()
    .aggregate(lambda x: np.mean(x))
)

# Define Context Relevance Feedback
f_context_relevance = (
    Feedback(
        provider.context_relevance, name="Context Relevance"
    )
    .on_input_output()
    .aggregate(lambda x: np.mean(x))
)

# Collect all feedback functions
feedbacks = [f_groundedness, f_answer_relevance, f_context_relevance]

# If you want a guardrail function separately:
# f_guardrail = Feedback(
#     provider.context_relevance, name="Context Guardrail"
# ).on_input_output().aggregate(lambda x: np.mean(x))
