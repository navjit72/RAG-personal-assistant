## Activate python virtual env
`source <venv_name>/bin/activate`

## Install "AI power tools"

#### Core AI Orchestration
`pip install langchain langchain-openai langchain-community`

#### The Vector Database (stores your document "memory")
`pip install chromadb`

#### Document processing
`pip install pypdf tiktoken`

#### The User Interface
`pip install streamlit`

#### Essential Data Science tools
`pip install numpy pandas matplotlib`

## Ollama

#### Stop ollama models
`ollama ps` - Lists running models
`ollama stop <model_name> - Stops specific model