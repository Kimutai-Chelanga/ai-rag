"""
LLMResponseAgent: Handles LLM-based response generation for the agentic RAG chatbot.

Production Notes:
- Integrates with Google Gemini and Groq LLMs for response generation.
- Receives context from RetrievalAgent, prepares prompts, and sends answers to ChatAgent and UI.
- Designed for extensibility: add more LLM providers or prompt strategies as needed.

Features:
- Gemini primary provider
- Automatic Groq fallback
- Better exception handling
- Configurable model names
- Retry-safe architecture

Fixes Applied:
- Chunks and sources are deduplicated before prompt construction to prevent
  the same content being passed multiple times when a document is indexed
  more than once in the vector store.
"""

import os
import time
import traceback

import google.generativeai as genai
import groq

from agents.base_agent import BaseAgent
from config.settings import (
    DEFAULT_LLM_PROVIDER,
    FALLBACK_LLM_PROVIDER,
    GEMINI_API_KEY,
    GROQ_API_KEY,
)
from models.mcp import AgentID, MessageType
from utils.logger import Logger


class LLMResponseAgent(BaseAgent):
    _logger = Logger("LLMResponseAgent")

    """
    Agent responsible for generating LLM responses.

    Handles:
      - Receiving context from RetrievalAgent
      - Deduplication of retrieved chunks and sources
      - Prompt construction and LLM invocation
      - Sending answers to ChatAgent and UI
      - Automatic provider fallback
    """

    def __init__(self):
        self._logger.info("LLMResponseAgent.__init__ called")

        super().__init__(AgentID.LLM)

        # Configurable models
        self.gemini_model_name = os.getenv(
            "GEMINI_MODEL",
            "gemini-2.5-flash"
        )

        self.groq_model_name = os.getenv(
            "GROQ_MODEL",
            "llama3-70b-8192"
        )

        self.gemini_model = None
        self.groq_client = None

        self._init_gemini()
        self._init_groq()

        self.register_handler(
            MessageType.CONTEXT_RESPONSE,
            self._handle_context_response
        )

    def start(self):
        self._logger.info("LLMResponseAgent.start called")
        self.logger.info("LLMResponseAgent started")

    # =========================================================
    # PROVIDER INITIALIZATION
    # =========================================================

    def _init_gemini(self):
        self._logger.info("_init_gemini called")

        try:
            if not GEMINI_API_KEY:
                raise ValueError("Missing GEMINI_API_KEY")

            genai.configure(api_key=GEMINI_API_KEY)

            self.gemini_model = genai.GenerativeModel(
                self.gemini_model_name
            )

            self.logger.info(
                f"Gemini initialized successfully: {self.gemini_model_name}"
            )

        except Exception as e:
            self.logger.error(
                f"Failed to initialize Gemini: {str(e)}\n{traceback.format_exc()}"
            )
            self.gemini_model = None

    def _init_groq(self):
        self._logger.info("_init_groq called")

        try:
            if not GROQ_API_KEY:
                raise ValueError("Missing GROQ_API_KEY")

            self.groq_client = groq.Client(api_key=GROQ_API_KEY)

            self.logger.info(
                f"Groq initialized successfully: {self.groq_model_name}"
            )

        except Exception as e:
            self.logger.error(
                f"Failed to initialize Groq: {str(e)}\n{traceback.format_exc()}"
            )
            self.groq_client = None

    # =========================================================
    # DEDUPLICATION HELPERS
    # =========================================================

    def _deduplicate_chunks(self, chunks: list) -> list:
        """
        Remove duplicate chunks while preserving original order.
        Comparison is done on stripped text to catch whitespace-only differences.
        """
        seen = set()
        unique = []
        for chunk in chunks:
            normalized = chunk.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                unique.append(chunk)
        return unique

    def _deduplicate_sources(self, sources: list) -> list:
        """
        Remove duplicate source paths while preserving original order.
        """
        return list(dict.fromkeys(sources))

    # =========================================================
    # MAIN MESSAGE HANDLER
    # =========================================================

    def _handle_context_response(self, message):
        self._logger.info(
            f"_handle_context_response called with message: {message}"
        )

        payload = message.payload

        query = payload.get("query", "")
        chunks = payload.get("chunks", [])
        sources = payload.get("sources", [])

        trace_id = message.trace_id

        self.logger.info(
            f"Received context response for query: {query}",
            trace_id=trace_id
        )

        self.logger.info(
            f"Context contains {len(chunks)} chunks and {len(sources)} sources "
            f"(before deduplication)",
            trace_id=trace_id
        )

        # Deduplicate before building prompt and returning sources to UI
        chunks = self._deduplicate_chunks(chunks)
        sources = self._deduplicate_sources(sources)

        self.logger.info(
            f"After deduplication: {len(chunks)} chunks and {len(sources)} sources",
            trace_id=trace_id
        )

        # Request chat history
        self.send_message(
            receiver=AgentID.CHAT,
            msg_type=MessageType.CHAT_HISTORY_REQUEST,
            payload={"session_id": trace_id},
            trace_id=trace_id
        )

        prompt = self._prepare_prompt(query, chunks)

        try:
            self.logger.info(
                f"Generating response using provider: {DEFAULT_LLM_PROVIDER}"
            )

            response = self._generate_response(
                prompt=prompt,
                provider=DEFAULT_LLM_PROVIDER
            )

            self.logger.info("LLM response generated successfully")

        except Exception as e:
            self.logger.error(
                f"All LLM providers failed: {str(e)}\n{traceback.format_exc()}"
            )

            response = (
                "I'm sorry, but the language model service is currently "
                "unavailable. Please try again shortly."
            )

        # Send response to CHAT
        self.send_message(
            receiver=AgentID.CHAT,
            msg_type=MessageType.LLM_RESPONSE,
            payload={
                "response": response,
                "session_id": trace_id,
                "sources": sources
            },
            trace_id=trace_id
        )

        # Send response to UI
        self.send_message(
            receiver=AgentID.UI,
            msg_type=MessageType.LLM_RESPONSE,
            payload={
                "response": response,
                "sources": sources
            },
            trace_id=trace_id
        )

    # =========================================================
    # PROMPT PREPARATION
    # =========================================================

    def _prepare_prompt(self, query, chunks):
        self._logger.info(
            f"_prepare_prompt called: query={query}, "
            f"chunks_count={len(chunks) if chunks else 0}"
        )

        if not chunks or all(not c.strip() for c in chunks):

            prompt = f"""
You are a helpful assistant that answers questions based ONLY on the provided context.

There is no relevant information in the context for this question.

CONTEXT:

USER QUESTION:
{query}

ANSWER:
I don't have enough information to answer this question.
"""

        else:
            context = "\n\n".join(
                [
                    f"[Chunk {i + 1}]:\n{chunk}"
                    for i, chunk in enumerate(chunks)
                ]
            )

            prompt = f"""
You are a precise and reliable assistant.

Answer the user's question using ONLY the information from the provided context.

Instructions:
- If multiple context chunks are relevant, synthesize them into a clear, well-structured answer.
- Ignore irrelevant or repetitive context.
- Do not invent or assume facts beyond the context.
- If the context does not provide enough information, reply exactly:
  "I don't have enough information to answer this question."
- Keep the answer concise, coherent, and factually grounded.
- Reference chunks inline where relevant (e.g., [Chunk 2], [Chunk 5]).

CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

        return prompt

    # =========================================================
    # RESPONSE GENERATION
    # =========================================================

    def _generate_response(self, prompt, provider="gemini"):
        self._logger.info(
            f"_generate_response called: provider={provider}"
        )

        providers_to_try = []

        # Primary provider
        if provider == "gemini":
            providers_to_try.append("gemini")

            if FALLBACK_LLM_PROVIDER:
                providers_to_try.append(FALLBACK_LLM_PROVIDER)

        elif provider == "groq":
            providers_to_try.append("groq")

            if FALLBACK_LLM_PROVIDER:
                providers_to_try.append(FALLBACK_LLM_PROVIDER)

        else:
            providers_to_try = ["gemini", "groq"]

        attempted = set()

        for current_provider in providers_to_try:

            if current_provider in attempted:
                continue

            attempted.add(current_provider)

            try:
                self.logger.info(
                    f"Trying provider: {current_provider}"
                )

                # ==========================================
                # GEMINI
                # ==========================================

                if current_provider == "gemini":

                    if not self.gemini_model:
                        raise Exception("Gemini model not initialized")

                    response = self.gemini_model.generate_content(prompt)

                    if not response.text:
                        raise Exception("Empty response from Gemini")

                    self.logger.info("Gemini response successful")

                    return response.text

                # ==========================================
                # GROQ
                # ==========================================

                elif current_provider == "groq":

                    if not self.groq_client:
                        raise Exception("Groq client not initialized")

                    completion = self.groq_client.chat.completions.create(
                        model=self.groq_model_name,
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.2,
                        max_tokens=1024
                    )

                    response_text = (
                        completion
                        .choices[0]
                        .message
                        .content
                    )

                    if not response_text:
                        raise Exception("Empty response from Groq")

                    self.logger.info("Groq response successful")

                    return response_text

            except Exception as e:
                self.logger.error(
                    f"{current_provider.upper()} failed: {str(e)}\n{traceback.format_exc()}"
                )

                # Small delay before fallback
                time.sleep(1)

                continue

        # If all providers fail
        raise Exception(
            "All configured LLM providers failed."
        )