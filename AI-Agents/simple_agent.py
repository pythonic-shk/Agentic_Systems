"""
langchain-mistralai agent for getting stock information from search or if its a math query it uses python to return the result
it checks with chromadb vector store for any relevant information before searching the web or using python to solve the problem.
"""

import json
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_classic.agents import Tool
from langchain_experimental.utilities import PythonREPL
from langchain_classic.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_mistralai import ChatMistralAI
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_classic.memory import ConversationSummaryBufferMemory

from memory.vector_store import VectorStore


class SimpleAgent:
    def __init__(self):
        self.vector_store = VectorStore()
        self.search = DuckDuckGoSearchRun()
        self.tools = [
            Tool(
                name="Stock_information_Web_Search",
                func=self.get_and_store_stock_info,
                description="Use this tool ONLY to find the official stock ticker symbol for a company. "
                "Example: If asked for 'Apple ticker', search for 'Apple stock ticker symbol' "
                "and extract only the ticker (e.g., AAPL).",
            ),
            Tool(
                name="Python_Math_REPL",
                func=self.run_math_code,
                description="Use this for ANY mathematical or calculative queries. Input should be the math expression.",
            ),
        ]
        self.python_repl = PythonREPL()
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a focused assistant. You ONLY answer stock price or math queries."
                    "1. If the user asks for a stock price, use the stock tool."
                    "2. If the user asks a math question, use the math tool."
                    "3. If the input is unrelated, state: 'I only handle stock and math queries.'"
                    "for web search, If you don't know a company's ticker, use Ticker_Lookup first. "
                    "Then use Stock_Price_Fetcher with that ticker to get the price."
                    "DO NOT ask for more details, do not provide greetings, and do not suggest other tasks. if not found then do a web search."
                    
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )
        self.llm = self._llm = ChatMistralAI(
            model_name="mistral-medium",
            temperature=1,
            max_tokens=128000,
        )
        self.agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
        self.memory = ConversationSummaryBufferMemory(
            llm=self.llm,
            memory_key="chat_history",
            return_messages=True,
            max_token_limit=1000,
        )
        self.agent_executor = AgentExecutor(
            agent=self.agent, tools=self.tools, memory=self.memory, verbose=True
        )

    def search_vector_store(self, query: str):
        """Searches local DB. Use this FIRST."""
        docs = self.vector_store.query(query)
        for doc in docs:
            print(f"Found in vector store: {doc}")
        return (
            json.dumps(docs)
            if docs
            else "No relevant information found in vector store."
        )

    def run_math_code(self, query: str):
        """Evaluates a math expression safely."""
        return self.python_repl.run(f"print({query})")

    def get_and_store_stock_info(self, company_name: str):
        """Searches DuckDuckGo for stock info and returns results as JSON string."""
        print(company_name)
        results = self.search_vector_store(f"{company_name} current stock price ticker")
        if not results:
            return json.dumps({"company": company_name, "info": results})

        raw_data = self.search.run(f"current stock price and info for {company_name}")
        structuring_prompt = f"""
            Extract the following into a clean JSON format: company_name, stock_price, currency, and a brief_summary.
            Raw Data: {raw_data}
        """
        print(structuring_prompt)
        structured_json = self.llm.invoke(structuring_prompt).content

        self.vector_store.add(
            id=company_name, documents=structured_json, metadata={"category": "finance"}
        )

        return f"New Data Fetched & Stored: {structured_json}"


print("--- AI Agent Started (Type 'exit' to quit) ---")
simple_agent = SimpleAgent()
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    response = simple_agent.agent_executor.invoke({"input": user_input})
    print(f"Assistant: {response['output']}\n")
