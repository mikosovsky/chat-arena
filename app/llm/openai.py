from langchain_openai import ChatOpenAI
from config.llm_settings import LLMOpenAISettings
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.messages import HumanMessage


class OpenAILLM:
    def __init__(self, model_name: str, config: RunnableConfig):

        settings = LLMOpenAISettings()
        summarization_model = ChatOpenAI(
            model_name="gpt-5-mini", api_key=settings.api_key
        )
        client = ChatOpenAI(model_name=model_name, api_key=settings.api_key)
        checkpointer = InMemorySaver()
        self.agent = create_agent(
            client,
            middleware=[SummarizationMiddleware(model=summarization_model)],
            checkpointer=checkpointer,
        )
        self.config = config

    def invoke(self, message: str):
        human_message = HumanMessage(content=message)
        return self.agent.invoke({"messages": [human_message]}, config=self.config)
