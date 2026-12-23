"""What flows through each port of the language model nodes."""

from __future__ import annotations

LANGUAGE_MODEL_IN = "The language model to train, from Language Model or an earlier training. Only its LoRA adapter changes."
LANGUAGE_MODEL_OUT = "The model with the adapter just trained; the adapter is also saved to disk. Connect to LLM Evaluation, another training or GGUF Export."
LANGUAGE_OPTIMIZER = "The update rule and learning rate, from Optimizer. Without it, AdamW runs with the learning rate set on this node."
LANGUAGE_LOSS = "The final loss of this training. Connect to Metrics & Tracking or Compare Metrics."
TOKENIZER_OF_MODEL = "The model you will train, from Language Model. Its tokenizer and chat template are used, so the text matches what it expects."
PAIRS_IN = "Pairs of a better and a worse answer to the same question, from Preference Formatter."

PORTS: dict[str, dict[str, dict[str, str]]] = {
    "llm_dataset_loader": {
        "outputs": {
            "data": "The rows of the file, such as questions, answers or plain text. Connect to Chat Formatter, Preference Formatter or Corpus Builder.",
        },
    },
    "llm_model": {
        "outputs": {
            "model": "The language model with its LoRA settings. Connect to the formatter that prepares the data and to the node that trains it.",
        },
    },
    "llm_chat_formatter": {
        "inputs": {
            "model": TOKENIZER_OF_MODEL,
            "data": "The conversations or texts to turn into tokens, from LLM Dataset.",
        },
        "outputs": {
            "tokens": "The conversations as tokens, with marks on the parts the model should learn. Connect to LLM Supervised Training, or first to Sequence Packer.",
        },
    },
    "llm_sequence_packer": {
        "inputs": {
            "tokens": "The separate token sequences to join, from Chat Formatter. None may be longer than the length set here, and none may contain pictures.",
        },
        "outputs": {
            "tokens": "Fewer, fuller sequences, so less computing is wasted. The texts inside do not see each other. Connect to LLM Supervised Training.",
        },
    },
    "llm_preference_formatter": {
        "inputs": {
            "data": "Rows with a chosen and a rejected answer, from LLM Dataset.",
            "model": TOKENIZER_OF_MODEL,
        },
        "outputs": {
            "pairs": "The chosen and rejected answers as tokens. Connect to Preference Training or Reward Model Trainer.",
        },
    },
    "llm_synthetic_generator": {
        "inputs": {
            "model": "The model that writes the answers, from Language Model.",
            "data": "The questions to answer, from LLM Dataset.",
        },
        "outputs": {
            "data": "The same rows with the generated answers added. Connect to Answer Verifier to check them, or to Chat Formatter to train on them.",
        },
    },
    "llm_sft_loss": {
        "inputs": {
            "model": LANGUAGE_MODEL_IN,
            "tokens": "The example conversations to learn from, from Chat Formatter or Sequence Packer.",
            "optimizer": LANGUAGE_OPTIMIZER,
        },
        "outputs": {
            "model": LANGUAGE_MODEL_OUT,
            "metrics": LANGUAGE_LOSS,
        },
    },
    "llm_evaluator": {
        "inputs": {
            "model": "The model to test: a language model, or a text model from Train Model From Scratch.",
            "tokens": "The test text, from Chat Formatter, or from Tokenized Dataset Cache for a model trained from scratch. Use text that was not trained on.",
        },
        "outputs": {
            "metrics": "The perplexity (lower is better) and a sample of generated text. Connect to Compare Metrics or Metrics & Tracking.",
        },
    },
    "llm_alignment_objective": {
        "inputs": {
            "model": LANGUAGE_MODEL_IN,
            "pairs": PAIRS_IN,
            "optimizer": LANGUAGE_OPTIMIZER,
        },
        "outputs": {
            "model": LANGUAGE_MODEL_OUT,
            "metrics": LANGUAGE_LOSS,
        },
    },
    "llm_reward_verifier": {
        "inputs": {
            "data": "The rows whose answers are checked, for example from Synthetic Answers.",
        },
        "outputs": {
            "reward": "1 for each answer that passed and 0 for each that failed. Connect to Data Preview / Probe to look at them.",
            "data": "Only the rows whose answer passed. Connect to Chat Formatter to train on them.",
        },
    },
    "model_export_gguf": {
        "inputs": {
            "model": "The language model to convert, from Language Model or a language training. A trained adapter is merged into it first.",
        },
        "outputs": {
            "file": "The GGUF file, for programs such as Ollama or llama.cpp. It is written even if nothing is connected.",
        },
    },
    "llm_grpo": {
        "inputs": {
            "model": LANGUAGE_MODEL_IN,
            "data": "The questions to practise on, from LLM Dataset. The model answers each one several times and learns from the answers that pass the check.",
            "optimizer": LANGUAGE_OPTIMIZER,
        },
        "outputs": {
            "model": LANGUAGE_MODEL_OUT,
            "metrics": LANGUAGE_LOSS,
        },
    },
    "llm_corpus": {
        "inputs": {
            "data": "The documents to clean, from LLM Dataset. Repeated ones are removed.",
        },
        "outputs": {
            "data": "The documents to train on. Connect to Tokenizer Trainer and Tokenized Dataset Cache.",
            "validation": "Documents kept aside to test the model on text it never saw. Connect to a second Tokenized Dataset Cache and then to LLM Evaluation.",
        },
    },
    "llm_tokenizer": {
        "inputs": {
            "data": "The training documents from which the vocabulary is learned, from Corpus Builder. Keep validation text out.",
        },
        "outputs": {
            "tokenizer": "The new vocabulary, also saved as tokenizer.json. Connect to Tokenized Dataset Cache and Tokenizer Inspector.",
        },
    },
    "llm_tokenizer_inspector": {
        "inputs": {
            "tokenizer": "The vocabulary to look at, from Tokenizer Trainer.",
        },
        "outputs": {
            "metrics": "How the test text is cut into tokens, and how many bytes each one covers. Connect to Data Preview / Probe or Compare Metrics.",
        },
    },
    "llm_token_cache": {
        "inputs": {
            "data": "The documents to turn into tokens: the training or the validation output of Corpus Builder.",
            "tokenizer": "The vocabulary to use, from Tokenizer Trainer. Training and validation must share the same one.",
        },
        "outputs": {
            "tokens": "The text cut into windows of equal length, kept on disk for reuse. Connect to Train Model From Scratch or LLM Evaluation.",
        },
    },
    "llm_benchmark": {
        "inputs": {
            "model": "The model that takes the test, from Language Model, a language training or Train Model From Scratch.",
            "data": "Multiple-choice questions with their choices and the right answer, from LLM Dataset.",
        },
        "outputs": {
            "metrics": "The share of questions answered correctly. Connect to Compare Metrics to compare two models.",
        },
    },
    "metrics_compare": {
        "inputs": {
            "a": "The results to start from, such as the model before training.",
            "b": "The results to compare with A. Both must come from the same test on the same data.",
        },
        "outputs": {
            "metrics": "The change in every shared number (B minus A). Connect to Data Preview / Probe or Metrics & Tracking.",
        },
    },
    "llm_reward_model": {
        "inputs": {
            "model": "The language model that reads the answers, from Language Model. It stays frozen; only a small scoring part is trained.",
            "pairs": PAIRS_IN,
            "optimizer": LANGUAGE_OPTIMIZER,
        },
        "outputs": {
            "reward": "The trained judge that scores answers. Connect to Language PPO, using the same language model there.",
            "metrics": LANGUAGE_LOSS,
        },
    },
    "llm_ppo": {
        "inputs": {
            "model": "The language model to improve, from Language Model. It must be the one the reward model was trained with.",
            "data": "The questions the model practises answering, from LLM Dataset.",
            "reward": "The judge that scores each answer, from Reward Model Trainer. The model learns to get higher scores.",
            "optimizer": LANGUAGE_OPTIMIZER,
        },
        "outputs": {
            "model": LANGUAGE_MODEL_OUT,
            "metrics": LANGUAGE_LOSS,
        },
    },
}
