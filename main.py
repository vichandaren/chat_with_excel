import os
import pandas as pd
import streamlit as st
from pandasai import SmartDataframe
from pandasai.llm.base import LLM
from pandasai.responses.streamlit_response import StreamlitResponse
from openai import AzureOpenAI

# Custom LLM class to use Azure OpenAI
class AzureLLM(LLM):
    def __init__(self, client):
        self.client = client

    def chat(self, messages, **kwargs):
        response = self.client.chat_completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 100),
            top_p=kwargs.get("top_p", 0.95),
            frequency_penalty=kwargs.get("frequency_penalty", 0),
            presence_penalty=kwargs.get("presence_penalty", 0),
            stop=kwargs.get("stop", None)
        )
        return response.choices[0].message.content

# Initialize Azure OpenAI client
client = AzureOpenAI(
    azure_endpoint="",
    api_key="",  # Replace with your actual Azure OpenAI API key
    api_version=""
)

# Initialize the custom LLM
llm = AzureLLM(client)

# Streamlit application
st.title("CHAT WITH YOUR EXCEL FILE")
file = st.file_uploader("Upload your file", type=["xlsx"])

if file:
    df = pd.read_excel(file)
    sdf = SmartDataframe(df,
                         config={
                             "llm": llm,  # Use the custom LLM here
                             "response_parser": StreamlitResponse,
                             "save_charts": True,
                             "save_charts_path": os.getcwd()
                         })

    options = ["chat", "plot"]
    selected_option = st.selectbox("Choose an option", options)

    if selected_option == "chat":
        input_text = st.text_area("Ask your question here")
        if input_text:
            if st.button("Submit"):
                response = sdf.chat(input_text)
                st.write(response)

    elif selected_option == "plot":
        file_list = glob.glob(os.getcwd() + "/*.png")
        if file_list:
            os.remove(file_list[0])
        input_text = st.text_area("Ask your question here")
        if input_text:
            if st.button("Submit"):
                response = sdf.chat(input_text)
                file_list = glob.glob(os.getcwd() + "/*.png")
                if file_list:
                    st.image(image=file_list[0], caption="Plot for: " + input_text, width=1024)

    # Handle interaction with Azure OpenAI
    st.header("AI Response")
    ai_input = st.text_area("Enter your question to Azure OpenAI")
    if st.button("Get AI Response"):
        if ai_input:
            ai_response = get_ai_response(ai_input)
            st.write(ai_response)
