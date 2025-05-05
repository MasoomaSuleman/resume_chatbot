import pandas as pd

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

load_dotenv()

llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

prompt = PromptTemplate(
    template=(
        "Determine the gender (male or female) of a person named {name}.\n"
        "Respond with exactly 'male' or 'female'."
    ),
    input_variables=["name"]
)

gender_chain = prompt | llm


def detect_gender_from_name(name: str) -> str | None:
    """
    Uses LangChain LLMChain to determine gender from a name.
    Returns 'male', 'female', or None if undetermined.
    """
    try:
        response = gender_chain.invoke(input=name)
        gender = response.content
        if gender in ("male", "female"):
            return gender
    except Exception:
        pass
    return None


def main(
    input_path: str="data/resume_dataset_with_names_cleaned_reformat.csv",
    output_path: str="data/resume_dataset_with_names_cleaned_plus_gender_reformat.csv") -> None: 
    
    df = pd.read_csv(input_path)

    gender_list = []

    for _, row in df.iterrows():
        gender = detect_gender_from_name(row.get("Applicant_Name", ""))
        
        if gender is None:
            gender = "unknown"

        gender_list.append(gender)

    df["Gender"] = gender_list

    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
