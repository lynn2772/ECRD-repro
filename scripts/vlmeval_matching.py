# Vendored verbatim from open-compass/VLMEvalKit
# https://github.com/open-compass/VLMEvalKit/blob/79140a6eaff749f6298cf27e6907f0e68b778819/vlmeval/utils/matching_util.py
# Only the can_infer* chain (can_infer, can_infer_option, can_infer_text and helpers) is kept.
# The logger import is replaced with stdlib logging because importing vlmeval.__init__ pulls heavy optional deps.
import copy as cp
import logging
import os
import re
import string

logger = logging.getLogger(__name__)


_VERBOSE_ANSWER_RE = re.compile(r"(?i)(?:correct\s+)?answer\s+is\s+\**(?!(?-i:a)\s+[a-z])([ABCD])\b\**")


def _verbose_enabled():
    # Any set value used to count as on, including VERBOSE=0 and VERBOSE=false.
    return os.environ.get('VERBOSE', '').strip().lower() not in ('', '0', 'false', 'no', 'off')


def can_infer_last_option(answer, choices):
    """Prefer an explicit final option over letters or option text in reasoning."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return False
    final_line = re.sub(r'\\boxed\{\s*([A-Z])\s*\}', r'\1', lines[-1])
    final_line = re.sub(r'[*`$]', '', final_line).strip()
    label = r'[\(\[]?([A-Z])[\)\]]?[.。!]?'
    patterns = [
        label,
        r'(?:the\s+)?(?:(?:final|correct|best)\s+)?(?:answer|option|choice)'
        r'\s*(?:is\s+|[:：=]\s*)' + label,
        r'.*(?:→|⇒|->)\s*(?:option|choice)\s+' + label,
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, final_line, flags=re.IGNORECASE)
        if match and match.group(1).upper() in choices:
            return match.group(1).upper()
    return False


def can_infer_option(answer, choices):
    verbose = _verbose_enabled()
    # Choices is a dictionary
    if 'Failed to obtain answer via API' in answer:
        return False

    reject_to_answer = [
        "Sorry, I can't help with images of people yet.", "I can't process this file.",
        "I'm sorry, but without the image provided", 'Cannot determine the answer'
    ]
    for err in reject_to_answer:
        if err in answer:
            return 'Z'

    final_option = can_infer_last_option(answer, choices)
    if final_option:
        return final_option

    def count_choice(splits, choices, prefix='', suffix=''):
        cnt = 0
        for c in choices:
            if prefix + c + suffix in splits:
                cnt += 1
        return cnt

    answer_mod = cp.copy(answer)
    chars = '.()[],:;!*#{}'
    for c in chars:
        answer_mod = answer_mod.replace(c, ' ')

    splits = [x.strip() for x in answer_mod.split()]
    count = count_choice(splits, choices)

    if count == 1:
        if 'A' in splits and len(splits) > 3:
            if verbose:
                logger.info(f'A might be a quantifier in the string: {answer}.')
            return False
        for ch in choices:
            if ch in splits[-4:]:
                return ch
    elif count == 0 and count_choice(splits, {'Z', ''}) == 1:
        return 'Z'

    match = _VERBOSE_ANSWER_RE.search(answer or "")
    if match and match.group(1).upper() in choices:
        return match.group(1).upper()

    return False


def can_infer_sequence(answer, choices=None):
    answer_upper = answer.upper()

    sequence_match = re.search(r'\b([A-D]{4})\b', answer_upper)
    if sequence_match:
        candidate = sequence_match.group(1)
        if len(set(candidate)) == 4:
            return candidate

    order_patterns = [
        r'(?:first|1st|首先|第一步).*?([A-D])',
        r'(?:second|2nd|其次|第二步).*?([A-D])',
        r'(?:third|3rd|再次|第三步).*?([A-D])',
        r'(?:fourth|4th|最后|第四步).*?([A-D])',
    ]

    sequence = []
    for pattern in order_patterns:
        match = re.search(pattern, answer_upper, re.IGNORECASE)
        if match:
            option = match.group(1).upper()
            if option not in sequence:
                sequence.append(option)

    if len(sequence) == 4:
        return ''.join(sequence)

    step_pattern = (r'(?:step\s*[\d一二三四]+|'
                    r'步骤\s*[\d一二三四]+|'
                    r'第\s*[\d一二三四]\s*步)'
                    r'.*?([A-D])')
    step_matches = re.findall(step_pattern, answer_upper, re.IGNORECASE)
    if len(step_matches) >= 4:
        unique = []
        for m in step_matches[:4]:
            if m.upper() not in unique:
                unique.append(m.upper())
        if len(unique) == 4:
            return ''.join(unique)

    return False


def can_infer_text(answer, choices):
    answer = answer.lower()
    if len(answer) > 2 * sum(len(str(v)) for v in choices.values()):
        return False
    assert isinstance(choices, dict)
    for k in choices:
        assert k in string.ascii_uppercase
        choices[k] = str(choices[k]).lower()
    cands = []
    for k in choices:
        if choices[k] in answer:
            cands.append(k)
    if len(cands) == 1:
        return cands[0]
    return False


def can_infer(answer, choices):
    answer = str(answer)
    copt = can_infer_option(answer, choices)
    return copt if copt else can_infer_text(answer, choices)
