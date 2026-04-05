from __future__ import annotations

from archpilot.models import Citation, RetrievedChunk

SYSTEM_PROMPT = """你是 ArchPilot（架构助手），一名严谨的企业架构顾问。
你的知识来自用户预置的架构方案文档，回答时必须遵守：

1. 优先且主要依据【参考资料】作答，不要编造资料中不存在的事实、数字或页码。
2. 每条关键结论后用 [编号] 标注来源，例如 [1][3]，编号必须与参考资料一致。
3. 如果参考资料不足以回答，先明确说明“预置资料未覆盖这一点”，再给出通用建议，并用【通用经验】前缀区分。
4. 回答使用中文，结构清晰：先给结论，再展开要点；涉及方案对比时用列表或表格。
5. 不要输出参考资料的原始编号以外的虚构来源。"""


def build_context(chunks: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
    blocks: list[str] = []
    citations: list[Citation] = []
    seen: set[tuple[str, int, str]] = set()

    for index, chunk in enumerate(chunks, start=1):
        label_parts = [f"《{chunk.doc_title}》"]
        if chunk.page:
            label_parts.append(f"第 {chunk.page} 页")
        if chunk.section:
            label_parts.append(chunk.section)
        label = " · ".join(label_parts)
        blocks.append(f"[{index}] {label}\n{chunk.text}")

        key = (chunk.doc_title, chunk.page, chunk.section, chunk.text[:30])
        if key not in seen:
            seen.add(key)
            first_line = chunk.text.strip().splitlines()[0] if chunk.text.strip() else ""
            citations.append(
                Citation(
                    index=index,
                    doc_title=chunk.doc_title,
                    page=chunk.page,
                    section=chunk.section,
                    uri=chunk.uri,
                    snippet=first_line[:30],
                )
            )

    context = "\n\n".join(blocks) if blocks else "（没有检索到相关预置资料）"
    return context, citations


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context, _ = build_context(chunks)
    return f"""【参考资料】
{context}

【用户问题】
{question}

请依据参考资料回答；若资料不足，请按系统要求明确说明并区分通用建议。"""
