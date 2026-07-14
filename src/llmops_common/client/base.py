from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

class BaseLLMClient(ABC):
    """
    Abstract base class for all Large Language Model client implementations.
    Enforces a standardized contract to ensure seamless provider swapping (e.g., Local to Cloud)
    without requiring modifications to the upper application layers.
    """

    @abstractmethod
    def generate(self, prompt: str, model: Optional[str] = None, options: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """
        Executes a single prompt-completion generation.
        
        Args:
            prompt: The input text string to be processed by the LLM.
            model: Target model identifier. Falls back to the provider's default if None.
            options: Provider-specific hyperparameter dictionary (e.g., temperature, top_p).
            **kwargs: Additional runtime arguments (e.g., keep_alive for local memory management).
            
        Returns:
            The generated text string.
        """
        pass

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], model: Optional[str] = None, options: Optional[Dict[str, Any]] = None, **kwargs) -> str:
        """
        Executes a multi-turn conversation based on a sequence of message dictionaries.
        
        Args:
            messages: A list of message objects, typically containing 'role' and 'content' keys.
            model: Target model identifier.
            options: Provider-specific hyperparameter dictionary.
            **kwargs: Additional runtime arguments.
            
        Returns:
            The generated text string for the latest turn.
        """
        pass