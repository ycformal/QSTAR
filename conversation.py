"""InternVL prompt templates adapted from FastChat and the Attention implementation.

https://github.com/lm-sys/FastChat/blob/main/fastchat/conversation.py
"""

from dataclasses import dataclass, field, replace


@dataclass
class Conversation:
    system_template: str
    system_message: str
    roles: tuple[str, str]
    sep: str
    messages: list = field(default_factory=list)

    def append_message(self, role, message):
        self.messages.append((role, message))

    def get_prompt(self):
        prompt = self.system_template.format(system_message=self.system_message) + self.sep
        for role, message in self.messages:
            prompt += role
            if message:
                if isinstance(message, tuple):
                    message = message[0]
                prompt += message + self.sep
        return prompt


_TEMPLATES = {
    'Hermes-2': Conversation(
        system_template='<|im_start|>system\n{system_message}',
        system_message='你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。',
        roles=('<|im_start|>user\n', '<|im_start|>assistant\n'),
        sep='<|im_end|>',
    ),
    'internlm2-chat': Conversation(
        system_template='<|im_start|>system\n{system_message}',
        system_message='你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。',
        roles=('<|im_start|>user\n', '<|im_start|>assistant\n'),
        sep='<|im_end|>',
    ),
    'phi3-chat': Conversation(
        system_template='<|system|>\n{system_message}',
        system_message='你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。',
        roles=('<|user|>\n', '<|assistant|>\n'),
        sep='<|end|>',
    ),
    'internvl2_5': Conversation(
        system_template='<|im_start|>system\n{system_message}',
        system_message='你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。',
        roles=('<|im_start|>user\n', '<|im_start|>assistant\n'),
        sep='<|im_end|>\n',
    ),
}


def get_conv_template(name):
    return replace(_TEMPLATES[name], messages=[])
