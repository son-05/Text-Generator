import gradio as gr
from transformers import pipeline

# Load pre-trained GPT model
generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

def generate_text(prompt):
    result = generator(
        prompt,
        max_length=100,
        do_sample=True,
        temperature=0.7
    )

    return result[0]["generated_text"]

demo = gr.Interface(
    fn=generate_text,
    inputs=gr.Textbox(
        lines=3,
        placeholder="Enter your prompt here..."
    ),
    outputs="text",
    title="GPT Text Generator",
    description="Generate meaningful text using a pre-trained GPT model."
)

demo.launch()