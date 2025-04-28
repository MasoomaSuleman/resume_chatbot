import os
import numpy as np
from trulens.core import Feedback
from trulens.core import Select
from trulens.providers.litellm import LiteLLM

from dotenv import load_dotenv

load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r'C:\Users\masoo\AppData\Roaming\gcloud\application_default_credentials.json'
provider = LiteLLM(model_engine='gemini-1.5-flash')
# provider = OpenAIProvider(model_engine="gpt-4o-mini")

# Define a groundedness feedback function
f_groundedness = (
    Feedback(
        provider.groundedness_measure_with_cot_reasons, name="Groundedness"
    )
    # .on(Select.RecordCalls.retrieve.rets.collect())
    .on_input()
    .on_output()
    .aggregate(lambda x: np.mean(x))
)
# # Question/answer relevance between overall question and answer.
# f_answer_relevance = (
#     Feedback(provider.relevance_with_cot_reasons, name="Answer Relevance")
#     .on_input()
#     .on(Select.RecordCalls.retrieve.rets[:])
#     # .on_output()
#     .aggregate(np.mean)
# )

# # Context relevance between question and each context chunk.
# f_context_relevance = (
#     Feedback(
#         provider.context_relevance, name="Context Relevance"
#     )
#     .on_input_output()
# )

feedbacks = [f_groundedness] #, f_answer_relevance, f_context_relevance]

# note: feedback function used for guardrail must only return a score, not also reasons
# f_guardrail = Feedback(
#     provider.context_relevance, name="Context Relevance"
# )