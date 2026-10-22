from aider.type_repomap import TypeRepoMap

from .editblock_coder import EditBlockCoder
from .type_annotation_prompts import TypeAnnotationPrompts


class TypeAnnotationCoder(EditBlockCoder):
    """EditBlock coder with type-annotation-specialized prompts and TypeRepoMap."""

    edit_format = "type-annotation"
    gpt_prompts = TypeAnnotationPrompts()

    def get_repo_map_class(self):
        return TypeRepoMap
