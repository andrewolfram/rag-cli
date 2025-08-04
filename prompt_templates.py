from llama_index.core.prompts import RichPromptTemplate    
    
qa_template = RichPromptTemplate(
"""
The following is some retrieved context:

<context>
{{ context_str }}
</context>

Using the context, answer the provided question:
{{ query_str }}
"""
)

refine_template =  RichPromptTemplate(
"""
The following is some new retrieved context:

<context>
{{ context_msg }}
</context>

And here is an existing answer to the query:
<existing_answer>
{{ existing_answer }}
</existing_answer>

Using both the new retrieved context and the existing answer, either update or repeat the existing answer to this query:
{{ query_str }}
"""
)

summarize_template =  RichPromptTemplate(
"""
You are summarizing content for a wiki.
The following is some new retrieved context:

<context>
{{ context_msg }}
</context>

Write a concise non-redundant summary answering the Question:
{{ query_str }}
"""
)