import ast
import json
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import google.generativeai as genai
import pandas as pd

GOOGLE_API_KEY = "AIzaSyDn1fk7-dbl1a9SzJPZYTGcM8ws8myDbvM"
genai.configure(api_key=GOOGLE_API_KEY)


llm = genai.GenerativeModel("gemini-1.5-flash")


EXTRACTION_PROMPT = """
You are an information extraction assistant.

Extract the following sections from this resume:
1. Name: The name of the person the resume belongs to.
2. Experience: All the professional experience, work experience, employment, experience that is mentioned in the resume.
3. Skills: All the skills that are mentioned in the resume.
4. Education: The education or degrees the person has obtained.

Return the output only in this JSON format:
{{
  "Name": "...",
  "Experience": "...",
  "Skills": "...",
  "Education": "..."
}}

Resume:
\"\"\"
{resume_text}
\"\"\"
"""



df = pd.read_csv("cleaned_resume.csv")
extracted_sections = []

for index, row in df.iterrows():

  prompt = EXTRACTION_PROMPT.format(resume_text=row['Resume'])  # Gemini has token limits, so truncate if needed
  print(prompt)

  response = llm.generate_content(prompt)
  # Remove the markdown code block markers
  print(response.text)
  cleaned_string = response.text.replace("```json", "").replace("```", "").strip()
  json_response = json.loads(cleaned_string, strict=False)
  json_response['Categoey'] = row['Category']
  extracted_sections.append(json_response)

print(extracted_sections)
df_extracted = pd.DataFrame(extracted_sections)
df_extracted.to_csv("extracted_resume.csv")
