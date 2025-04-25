from langchain.text_splitter import RecursiveCharacterTextSplitter
import pandas as pd
df = pd.read_csv("extracted_resume_50_formatted.csv")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []
metadatas = []

for idx, row in df[0:1].iterrows():
    resume_text = f"Experience: {row.get('Experience', '')}\nEducation: {row.get('Education', '')}\nSkills: {row.get('Skills', '')}"
    split_chunks = text_splitter.split_text(resume_text)

    for i, chunk in enumerate(split_chunks):
        chunks.append(chunk)
        metadatas.append({
            "row_id": idx,
            "chunk_index": i,
            "source": "resume",
            "experience": row.get("Experience", ""),
            "education": row.get("Education", ""),
            "skills": row.get("Skills", "")
        })
print(chunks)
print(metadatas)
