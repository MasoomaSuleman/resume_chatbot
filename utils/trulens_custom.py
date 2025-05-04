import os
import numpy as np
from trulens.core import Feedback
from trulens.core import Select
from trulens.providers.openai import OpenAI as OpenAIProvider
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI provider
provider = OpenAIProvider(model_engine="gpt-4o-mini")

f_groundedness = (
    Feedback(
        provider.groundedness_measure_with_cot_reasons,
        name="Groundedness"
    )
    .on(Select.RecordCalls.generate_completion.args.query)  
    .on(Select.RecordCalls.generate_completion.rets[0])     
    .on(Select.RecordCalls.retrieve.rets[0])                
    .aggregate(np.mean)
)

f_context_relevance = (
    Feedback(
        provider.context_relevance_with_cot_reasons,
        name="Context Relevance"
    )
    .on(Select.RecordCalls.retrieve.args.query)
    .on(Select.RecordCalls.retrieve.rets[0])
    .aggregate(np.mean)
)

f_answer_relevance = (
    Feedback(
        provider.relevance_with_cot_reasons,
        name="Answer Relevance"
    )
    .on_input()
    .on_output()
    .aggregate(np.mean)
)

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