# Plan: Mistral LangChain Agent Template

## TL;DR
Create a flexible Python template in mistral.py with a `MistralAgent` class that supports configurable Mistral LLM integration, multiple memory types (BufferMemory & SummaryMemory), and both simple prompt-response and full ReAct agent modes.

## Steps

### Phase 1: Core Class & LLM Setup
1. Create `MistralAgent` class with:
   - `api_key` attribute (loaded from env or constructor)
   - `model` attribute (default: mistral-medium, allows switching)
   - Lazy initialization of ChatMistralAI instance
2. Add model selection method to switch between mistral-small, mistral-medium, mistral-large

### Phase 2: Memory Implementation
3. Add configurable memory support:
   - `setup_buffer_memory()` — ConversationBufferMemory for simple history
   - `setup_summary_memory()` — ConversationSummaryMemory for long conversations
   - Memory type selection in constructor or via setter method
   - Store memory instance as class attribute

### Phase 3: Prompt & Chain Methods
4. Add basic LLMChain functionality:
   - `generate_prompt()` method to format custom prompts
   - `call()` or `run()` method for simple chat interactions
   - `chat_with_memory()` — LLMChain that uses memory for context
   - Return both response and updated memory state

### Phase 4: Agent & Tools Setup
5. Create agent infrastructure:
   - `setup_simple_agent()` — ConversationChain with memory (for basic agents)
   - `setup_agentic_mode()` — ReAct agent with tool bindings
   - Tool registry system to add custom tools/functions
6. Add common utility functions as tools:
   - Web search (via tool decorator)
   - Calculator stub
   - Document retrieval stub
7. Methods: `add_tool()`, `list_tools()`, `invoke_agent()`

### Phase 5: Configuration & Utilities
8. Add:
   - Temperature and max_tokens parameters (configurable)
   - System prompt/instructions customization
   - Logging/debug mode toggle
   - Session management (reset memory, clear history)

## Relevant Files
- `llm/mistral.py` — Main MistralAgent class (all implementation here)
- `requirements.txt` — Verify langchain and langchain-mistralai are present (update if needed)
- `prompts/` — Optional: store system prompts/templates as JSON or YAML
- `memory/` — Optional: persist memory snapshots between runs

## Verification
1. **Import & instantiation**: Can import MistralAgent and create instance with API key
2. **Model switching**: Can call `set_model()` and verify model attribute changes
3. **Memory setup**: Both `setup_buffer_memory()` and `setup_summary_memory()` create valid memory objects
4. **Simple chain**: `chat_with_memory()` returns response string and memory updates
5. **Agent mode**: `invoke_agent()` with a prompt returns valid LLM response
6. **Tool binding**: Can add custom tools and invoke_agent uses them

## Decisions
- **Memory default**: ConversationBufferMemory (simple start; user can switch)
- **LLMChain vs Agent**: Support both — simple chain for basic use, agent mode for tool-use
- **API key source**: Prefer environment variable `MISTRAL_API_KEY`; allow override in constructor
- **Scope excluded**: No RAG/vector DB integration yet; focus on pure LLM + memory + agents

## Further Considerations
1. **Error handling** — Add try/catch for API failures, invalid keys, rate limits
2. **Async support** — Consider async methods (e.g., `arun()`) for concurrent operations
3. **Testing** — Include docstring examples in each method for usage clarity
