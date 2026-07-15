from __future__ import annotations

import re
from typing import Any

from loguru import logger

from mineru.backend.pipeline.pipeline_middle_json_mkcontent import merge_para_with_text
from mineru.utils.enum_class import BlockType
from mineru.utils.llm_aided import (
    TITLE_BLOCK_TYPES,
    _collect_title_block_refs,
    _get_title_line_avg_height,
    _normalize_title_types,
    _sync_para_titles_to_preproc,
)


PATTERN_RANK = {
    "chapter": 0,
    "section": 1,
    "cn_ordinal": 2,
    "cn_paren": 3,
    "roman": 4,
    "alpha_upper": 5,
    "numeric_dot": 6,
    "paren_num": 7,
    "circled_num": 8,
    "alpha_lower": 9,
}

_CHAPTER_RE = re.compile(r'^第[一二三四五六七八九十百零\d]+章')
_SECTION_RE = re.compile(r'^第[一二三四五六七八九十百零\d]+节')
_CN_ORDINAL_RE = re.compile(r'^[一二三四五六七八九十]+、')
_CN_PAREN_RE = re.compile(r'^[（(][一二三四五六七八九十]+[）)]')
_ROMAN_RE = re.compile(
    r'^(X{0,3})(IX|IV|V?I{0,3})[\.\s]',
    re.IGNORECASE,
)
_NUMERIC_DOT_RE = re.compile(r'^(\d+(?:\.\d+)*)\.?\s')
_PAREN_NUM_RE = re.compile(r'^[（(]\d+[）)]')
_CIRCLED_NUM_RE = re.compile(r'^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]')
_ALPHA_UPPER_RE = re.compile(r'^[A-Z][\.\)]\s')
_ALPHA_LOWER_RE = re.compile(r'^[a-z][\.\)]\s')

TOP_LEVEL_KEYWORDS = frozenset({
    "abstract", "introduction", "conclusion", "conclusions",
    "summary", "summary and conclusions", "references",
    "acknowledgements", "acknowledgments", "acknowledgement", "acknowledgment",
    "bibliography", "appendix", "discussion", "related work",
    "background", "methodology", "methods", "results",
    "results and discussion", "experiments", "experimental",
    "evaluation", "literature review", "materials and methods",
    "data", "data sets",
    "摘要", "引言", "前言", "绪论", "概述", "总论",
    "结论", "总结", "结语", "参考文献", "致谢",
    "附录", "目录", "正文", "背景", "方法",
    "讨论", "结果", "实验", "分析",
})


def _classify_title(text: str) -> tuple[str, int] | None:
    text = text.strip()
    if not text:
        return None

    if _CHAPTER_RE.match(text):
        return ("chapter", 1)
    if _SECTION_RE.match(text):
        return ("section", 1)
    if _CN_ORDINAL_RE.match(text):
        return ("cn_ordinal", 1)
    if _CN_PAREN_RE.match(text):
        return ("cn_paren", 1)

    m = _ROMAN_RE.match(text)
    if m and (m.group(1) or m.group(2)):
        return ("roman", 1)

    m = _NUMERIC_DOT_RE.match(text)
    if m:
        depth = len(m.group(1).split('.'))
        return ("numeric_dot", depth)

    if _PAREN_NUM_RE.match(text):
        return ("paren_num", 1)
    if _CIRCLED_NUM_RE.match(text):
        return ("circled_num", 1)
    if _ALPHA_UPPER_RE.match(text):
        return ("alpha_upper", 1)
    if _ALPHA_LOWER_RE.match(text):
        return ("alpha_lower", 1)

    return None


def _is_top_level_keyword(title_text: str) -> bool:
    cleaned = title_text.strip().rstrip('.').lower()
    return cleaned in TOP_LEVEL_KEYWORDS


def _build_level_mapping(
    classifications: list[tuple[str, int] | None],
) -> dict[tuple[str, int], int]:
    observed: set[tuple[str, int]] = set()
    for cls in classifications:
        if cls is not None:
            observed.add(cls)

    if not observed:
        return {}

    sorted_pairs = sorted(observed, key=lambda x: (PATTERN_RANK[x[0]], x[1]))

    mapping: dict[tuple[str, int], int] = {}
    for i, pair in enumerate(sorted_pairs):
        mapping[pair] = min(i + 2, 5)

    return mapping


def _cluster_heights(heights: list[float], tolerance_ratio: float = 0.15) -> list[list[int]]:
    if not heights:
        return []

    indexed = sorted(enumerate(heights), key=lambda x: -x[1])
    clusters: list[list[int]] = []
    current_cluster: list[int] = [indexed[0][0]]
    current_height = indexed[0][1]

    for idx, h in indexed[1:]:
        if current_height > 0 and abs(h - current_height) / current_height <= tolerance_ratio:
            current_cluster.append(idx)
        else:
            clusters.append(current_cluster)
            current_cluster = [idx]
            current_height = h

    if current_cluster:
        clusters.append(current_cluster)

    return clusters


def _enforce_continuity(levels: list[int]) -> list[int]:
    if not levels:
        return levels

    result = list(levels)
    prev_level = 1
    for i, level in enumerate(result):
        if level > prev_level + 1:
            result[i] = prev_level + 1
        prev_level = result[i]
    return result


def rule_based_title_leveling(page_info_list: list[dict[str, Any]]) -> None:
    title_block_refs, title_types = _collect_title_block_refs(page_info_list)
    if not title_block_refs:
        return

    doc_title_refs: list[tuple] = []
    para_title_refs: list[tuple] = []

    for ref in title_block_refs:
        _, block = ref
        if block.get("type") == BlockType.DOC_TITLE:
            block["level"] = 1
            doc_title_refs.append(ref)
        else:
            para_title_refs.append(ref)

    if not para_title_refs:
        _normalize_title_types(doc_title_refs)
        _sync_para_titles_to_preproc(page_info_list)
        return

    texts = [merge_para_with_text(block) for _, block in para_title_refs]
    classifications = [_classify_title(t) for t in texts]
    level_mapping = _build_level_mapping(classifications)

    levels: list[int | None] = [None] * len(para_title_refs)

    for i, cls in enumerate(classifications):
        if cls is not None and cls in level_mapping:
            levels[i] = level_mapping[cls]
        elif _is_top_level_keyword(texts[i]):
            min_level = min(level_mapping.values()) if level_mapping else 2
            levels[i] = min_level

    unresolved_indices = [i for i, lv in enumerate(levels) if lv is None]

    if unresolved_indices:
        resolved_levels = [lv for lv in levels if lv is not None]
        if resolved_levels:
            default_level = min(resolved_levels)
        else:
            default_level = 2

        heights = [_get_title_line_avg_height(para_title_refs[i][1]) for i in unresolved_indices]
        clusters = _cluster_heights(heights)

        if len(clusters) > 1:
            for cluster_rank, cluster_indices in enumerate(clusters):
                cluster_level = min(default_level + cluster_rank, 5)
                for ci in cluster_indices:
                    levels[unresolved_indices[ci]] = cluster_level
        else:
            for i in unresolved_indices:
                levels[i] = default_level

    final_levels = _enforce_continuity([lv if lv is not None else 2 for lv in levels])

    for i, (_, block) in enumerate(para_title_refs):
        block["level"] = final_levels[i]

    _normalize_title_types(doc_title_refs)
    _normalize_title_types(para_title_refs)
    _sync_para_titles_to_preproc(page_info_list)

    title_count = len(doc_title_refs) + len(para_title_refs)
    level_dist: dict[int, int] = {}
    for lv in [1] * len(doc_title_refs) + final_levels:
        level_dist[lv] = level_dist.get(lv, 0) + 1
    logger.info(f"Rule-based title leveling: {title_count} titles, distribution: {level_dist}")
