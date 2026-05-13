"""
Python Class API to call Mistral LLM and use it in a LangChain Agent.

This module provides a flexible wrapper around the Mistral API that integrates
with LangChain for building conversational agents with memory support, tool binding,
and configurable LLM parameters.

Example:
    >>> agent = MistralAgent(api_key="your-key")
    >>> agent.setup_buffer_memory()
    >>> response = agent.chat_with_memory("What is Python?")
"""

import os
import logging
from typing import Any, Dict, List, Optional, Callable
from functools import lru_cache

from langchain_mistralai.chat_models import ChatMistralAI
from langchain_classic.memory import ConversationBufferMemory, ConversationSummaryMemory
from langchain_core.prompts import PromptTemplate
from langchain_core.utils import secret_from_env
from langchain.tools import tool
from langchain_classic.agents import AgentExecutor
from langchain.agents import create_agent
from langchain_classic.agents import Tool
from langchain_classic import hub
from langchain_classic.chains import LLMChain, ConversationChain
from pydantic import SecretStr

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MistralAgent:
    """
    A flexible agent class for interacting with Mistral LLM via LangChain.
    
    Supports:
    - Multiple Mistral models (small, medium, large)
    - Configurable conversation memory (Buffer or Summary)
    - Simple LLMChain and ReAct agent modes
    - Custom tool/function binding
    - Session management and debugging
    
    Attributes:
        api_key (str): Mistral API key (from env or constructor)
        model (str): Selected Mistral model (default: mistral-medium)
        temperature (float): LLM temperature (0.0-1.0)
        max_tokens (int): Maximum tokens in response
        system_prompt (str): System instruction for the LLM
        debug (bool): Enable debug logging
    """
    
    AVAILABLE_MODELS = ["mistral-small", "mistral-medium", "mistral-large"]
    
    def __init__(
        self,
        model: str = "mistral-medium",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_prompt: Optional[str] = None,
        debug: bool = False,
    ):
        """
        Initialize MistralAgent.
        
        Args:
            api_key: Mistral API key. If None, reads from MISTRAL_API_KEY env var.
            model: Mistral model to use. One of: mistral-small, mistral-medium, mistral-large
            temperature: Sampling temperature (0.0-1.0)
            max_tokens: Maximum response tokens
            system_prompt: System instruction for the LLM
            debug: Enable debug logging
        """
        if model not in self.AVAILABLE_MODELS:
            raise ValueError(f"Model must be one of {self.AVAILABLE_MODELS}")
        
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.debug = debug
        
        # Lazy-loaded components
        self._llm = None
        self._memory = None
        self._chain = None
        self._agent_executor = None
        self._tools: Dict[str, Tool] = {}
        
        if debug:
            logger.setLevel(logging.DEBUG)
            logger.debug(f"MistralAgent initialized: model={model}, temp={temperature}")
    
    # ============ LLM Initialization ============
    
    @property
    def llm(self) -> ChatMistralAI:
        """Lazy-load and cache the ChatMistralAI instance."""
        if self._llm is None:
            self._llm = ChatMistralAI(
                model_name=self.model,
                api_key=secret_from_env("MISTRAL_API_KEY", default=None),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            if self.debug:
                logger.debug(f"Initialized ChatMistralAI with model={self.model}")
        return self._llm
    
    def set_model(self, model: str) -> None:
        """
        Switch to a different Mistral model.
        
        Args:
            model: One of mistral-small, mistral-medium, mistral-large
        """
        if model not in self.AVAILABLE_MODELS:
            raise ValueError(f"Model must be one of {self.AVAILABLE_MODELS}")
        self.model = model
        self._llm = None  # Reset cached LLM
        if self.debug:
            logger.debug(f"Switched to model: {model}")
    
    def set_temperature(self, temperature: float) -> None:
        """Set sampling temperature (0.0-1.0)."""
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0")
        self.temperature = temperature
        self._llm = None
    
    def set_system_prompt(self, prompt: str) -> None:
        """Update system prompt for the LLM."""
        self.system_prompt = prompt
        self._chain = None  # Reset chain to use new prompt
    
    # ============ Memory Setup ============
    
    def setup_buffer_memory(self, memory_key: str = "chat_history") -> None:
        """
        Initialize ConversationBufferMemory for simple history storage.
        
        Args:
            memory_key: Key name for storing memory in chain
        """
        self._memory = ConversationBufferMemory(memory_key=memory_key)
        self._chain = None  # Reset chain to use new memory
        if self.debug:
            logger.debug("Buffer memory initialized")
    
    def setup_summary_memory(self, memory_key: str = "chat_history") -> None:
        """
        Initialize ConversationSummaryMemory for long conversations.
        
        Uses the LLM to summarize conversation history.
        
        Args:
            memory_key: Key name for storing memory in chain
        """
        self._memory = ConversationSummaryMemory(
            llm=self.llm,
            memory_key=memory_key,
        )
        self._chain = None  # Reset chain to use new memory
        if self.debug:
            logger.debug("Summary memory initialized")
    
    def get_memory(self) -> Optional[Any]:
        """Get current memory object."""
        return self._memory
    
    def clear_memory(self) -> None:
        """Clear conversation memory."""
        if self._memory:
            self._memory.clear()
            if self.debug:
                logger.debug("Memory cleared")
    
    # ============ Prompt & Chain Methods ============
    
    def generate_prompt(self, template: str, **kwargs) -> str:
        """
        Generate a formatted prompt from a template.
        
        Args:
            template: Prompt template with {variable} placeholders
            **kwargs: Variables to fill in the template
            
        Returns:
            Formatted prompt string
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            logger.error(f"Missing template variable: {e}")
            raise
    
    def call(self, prompt: str) -> str | list[str | dict[Any, Any]]:
        """
        Simple LLM call without memory.
        
        Args:
            prompt: Input prompt
            
        Returns:
            LLM response
        """
        response = self.llm.invoke([{"role": "user", "content": prompt}])
        return response.content
    
    def chat_with_memory(self, prompt: str) -> Dict[str, Any]:
        """
        Chat with the LLM using conversation memory.
        
        Args:
            prompt: User message
            
        Returns:
            Dictionary with 'response' and 'memory_updated' keys
        """
        if not self._memory:
            raise RuntimeError("Memory not initialized. Call setup_buffer_memory() or setup_summary_memory() first.")
        
        # Build LLMChain if not already built
        if self._chain is None:
            template = f"""{{chat_history}}

System: {self.system_prompt}

User: {{input}}
Assistant:"""
            prompt_obj = PromptTemplate(
                input_variables=["chat_history", "input"],
                template=template,
            )
            self._chain = LLMChain(
                llm=self.llm,
                prompt=prompt_obj,
                memory=self._memory,
            )
        
        response = self._chain.invoke({"input": prompt})
        if self.debug:
            logger.debug(f"Response: {response.get('output', '')[:100]}...")
        
        return {
            "response": response.get("output", ""),
            "memory_updated": True,
        }
    
    # ============ Agent & Tools Setup ============
    
    def add_tool(self, name: str, func: Callable, description: str) -> None:
        """
        Register a custom tool for the agent.
        
        Args:
            name: Tool name
            func: Callable function
            description: Tool description
        """
        self._tools[name] = Tool.from_function(
            func=func,
            name=name,
            description=description,
        )
        self._agent_executor = None  # Reset agent to register new tool
        if self.debug:
            logger.debug(f"Tool registered: {name}")
    
    def list_tools(self) -> List[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())
    
    def setup_simple_agent(self) -> ConversationChain:
        """
        Initialize a simple ConversationChain agent with memory.
        
        Returns:
            ConversationChain instance
        """
        if not self._memory:
            self.setup_buffer_memory()
        
        agent = ConversationChain(
            llm=self.llm,
            memory=self._memory,
            verbose=self.debug,
        )
        self._agent_executor = agent
        if self.debug:
            logger.debug("Simple agent initialized")
        return agent
    
    def setup_agentic_mode(self) -> AgentExecutor:
        """
        Initialize a ReAct agent with tool bindings.
        
        Requires tools to be registered via add_tool().
        
        Returns:
            AgentExecutor instance
        """
        if not self._tools:
            logger.warning("No tools registered. Agent will have no external capabilities.")
        
        # Build tool list
        tool_list = list(self._tools.values())
        
        # Use ReAct prompt from hub
        prompt = hub.pull("hwchase17/react")
        
        # Create ReAct agent
        agent = create_agent(self.llm, tool_list, system_prompt=prompt)
        self._agent_executor = AgentExecutor(
            agent=agent,
            tools=tool_list,
            verbose=self.debug,
            handle_parsing_errors=True,
        )
        if self.debug:
            logger.debug(f"Agentic mode initialized with {len(tool_list)} tools")
        return self._agent_executor
    
    def invoke_agent(self, prompt: str, mode: str = "simple") -> str:
        """
        Invoke the agent with a prompt.
        
        Args:
            prompt: User query
            mode: Agent mode - 'simple' or 'react'
            
        Returns:
            Agent response
        """
        if mode == "simple":
            if not self._agent_executor:
                self.setup_simple_agent()
            response = self._agent_executor.invoke({"input": prompt})
            return response.get("response", "")
        
        elif mode == "react":
            if not self._agent_executor:
                self.setup_agentic_mode()
            response = self._agent_executor.invoke({"input": prompt})
            return response.get("output", "")
        
        else:
            raise ValueError("Mode must be 'simple' or 'react'")
    
    # ============ Built-in Tools ============
    
    @tool
    def calculator(expression: str) -> str:
        """
        Evaluate a mathematical expression.
        
        Args:
            expression: Math expression (e.g., "2 + 2 * 3")
            
        Returns:
            Result of the calculation
        """
        try:
            result = eval(expression, {"__builtins__": {}})
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"
    
    def register_builtin_tools(self) -> None:
        """Register common utility tools."""
        self.add_tool(
            "calculator",
            self.calculator,
            "Evaluate mathematical expressions. Use this for calculations."
        )
        if self.debug:
            logger.debug("Built-in tools registered")
    
    # ============ Session Management ============
    
    def reset_session(self) -> None:
        """Clear memory and reset all chains."""
        self.clear_memory()
        self._chain = None
        self._agent_executor = None
        if self.debug:
            logger.debug("Session reset")
    
    def get_session_info(self) -> Dict[str, Any]:
        """Get current session information."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "memory_type": type(self._memory).__name__ if self._memory else None,
            "tools_count": len(self._tools),
            "debug": self.debug,
        }
    
    def __repr__(self) -> str:
        """String representation of the agent."""
        return (
            f"MistralAgent(model='{self.model}', "
            f"temperature={self.temperature}, "
            f"memory={'initialized' if self._memory else 'not initialized'}, "
            f"tools={len(self._tools)})"
        )


# ============ Example Usage ============
if __name__ == "__main__":
    # Example 1: Simple chat with memory
    try:
        agent = MistralAgent(debug=True)
        agent.setup_buffer_memory()
        
        # Chat with memory
        result = agent.chat_with_memory("What is machine learning?")
        print(f"Response: {result['response']}")
        
        # Print session info
        print(f"Session: {agent.get_session_info()}")
        
    except ValueError as e:
        print(f"Setup Error: {e}")
        print("Make sure MISTRAL_API_KEY environment variable is set")
    
    # Example 2: Using multiple models
    # agent.set_model("mistral-large")
    # agent.set_temperature(0.9)
    
    # Example 3: With tools (requires setup)
    # agent.register_builtin_tools()
    # agent.setup_agentic_mode()
    # response = agent.invoke_agent("What is 15 * 7?", mode="react")

