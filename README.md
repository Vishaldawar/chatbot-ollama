# chatbot-ollama
Repository to work on a RAG based chatbot to answer specific questions given context from longer texts.

The home page to RAG based chatbot app.

![homepage](https://github.com/Vishaldawar/chatbot-ollama/blob/main/pictures/homepage.png)

The App allows users to search any query like they use with apps like ChatGPT, perplexity etc. But it also allows them to specifically add URLs for documents they want to use as context for their queries. The LLM runs locally.

## RAG without URL

The App doesn't make it a compulsion to give any context, so any question can be asked and the response will be generated.

![rag_without_url](https://github.com/Vishaldawar/chatbot-ollama/blob/main/pictures/rag_without_url.png)


## RAG with URL

If the user however decides to use any context, the response changes in real time. RAGs work very well using ChromaDBs vector embeddings.

![rag_with_url](https://github.com/Vishaldawar/chatbot-ollama/blob/main/pictures/rag_with_url.png)