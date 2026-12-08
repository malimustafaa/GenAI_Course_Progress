import validators,streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader

#streamlit app
st.set_page_config(
    page_title="Text Summarization of YouTube or Website, using LangChain",
    page_icon="🪄",
    layout="wide"
)
st.title("📜Text Summarization of YouTube or Website")
st.subheader("Summarize URL")

#get the Groq API key and url (YT or Website)to be summarized
with st.sidebar: #making a field on sidebar of our page to take inpur groq api key as input
    groq_api_key = st.text_input("Enter your Groq API key", value = "",type="password")

url_to_summarize = st.text_input("URL",label_visibility="visible") 

if st.button("Summarize"):
    ## validate all the entered inputs
    if not groq_api_key.strip() or not url_to_summarize.strip():
        st.error("Please provide the required inputs.")
    elif not validators.url(url_to_summarize): #checking if entered url is valid or not 
        st.error("Please provide a valid URL.")
    else:
        try:
            with st.spinner("Summarizing content..."):
                llm = ChatGroq(model ="openai/gpt-oss-20b",groq_api_key=groq_api_key)
                if "youtube.com" in url_to_summarize:
                    loader = YoutubeLoader.from_youtube_url(url_to_summarize, add_video_info=False,language=["en","hi","ur"])
                    #hi = hindi, ur = urdu, en = english . Available languages for transcription
                else:
                    loader = UnstructuredURLLoader([url_to_summarize],ssl_verify=True) #we can keep ssl verify true false whatever we want
                    #we can also give list of urls (multiple) here 

                documents = loader.load()


                prompt_template = """ Provide summary of the follwoing content in 300 words: Content: {text}"""

                prompt = PromptTemplate(
                    input_variables=["text"],
                    template=prompt_template
                )
                ## creating chain for summarization
                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                summary = chain.run(documents)
                st.success(f"Summary: {summary}")
        except Exception as e:
            st.error(f"An error occurred: {e}")
              

