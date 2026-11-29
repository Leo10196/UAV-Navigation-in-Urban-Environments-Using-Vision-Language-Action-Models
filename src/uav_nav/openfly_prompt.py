"""Explicit prompt protocols; training format pinned to c075075 train/model/prompt_llama2.py."""
SYSTEM = ('You are a helpful language and vision assistant. '
          'You are able to understand the visual content that the user provides, '
          'and assist the user with a variety of tasks using natural language.')

def format_prompt(instruction, protocol='eval_raw'):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Expected nonempty instruction')
    if protocol == 'eval_raw':
        return instruction
    if protocol in ('train_llama2', 'train_aligned_v1', 'training_candidate_v1'):
        # Preserve upstream spelling, punctuation and whitespace exactly.
        message = f'What action should the robot take to {instruction.lower()}?'
        message = message.replace('<image>', '').strip()
        return f'[INST] <<SYS>\n{SYSTEM}\n<</SYS>>\n\n{message} [/INST]'
    raise ValueError(f'Unknown prompt protocol: {protocol}')
