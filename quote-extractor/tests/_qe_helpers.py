from src.schemas import Block, Chunk


def make_blocks(texts_by_page: list[list[str]]) -> list[Block]:
    out = []
    for p, texts in enumerate(texts_by_page, start=1):
        for i, t in enumerate(texts):
            out.append(Block(id=f"p{p}b{i}", page=p, text=t, bbox=(10.0, 20.0 * i, 200.0, 20.0 * i + 15),
                             source="text_layer"))
    return out


def make_chunk(cid: str, blocks: list[Block]) -> Chunk:
    parts, offsets, pos = [], [], 0
    for b in blocks:
        if parts:
            pos += 1
        offsets.append((b.id, pos, pos + len(b.text)))
        parts.append(b.text)
        pos += len(b.text)
    return Chunk(id=cid, text="\n".join(parts), page_start=blocks[0].page, page_end=blocks[-1].page,
                 block_ids=[b.id for b in blocks], block_offsets=offsets)


def make_chunks(blocks: list[Block], size: int = 2, overlap: int = 1) -> list[Chunk]:
    out, i, n = [], 0, 0
    while i < len(blocks):
        out.append(make_chunk(f"c{n}", blocks[i:i + size]))
        n += 1
        if i + size >= len(blocks):
            break
        i += size - overlap
    return out


DOC = [
    [
        "Договор аренды квартиры.",
        "Арендатор вносит залог в размере 50 000 рублей. Залог возвращается после окончания срока.",
        "Срок аренды составляет 11 месяцев с даты подписания договора.",
    ],
    [
        "Арендная плата вносится ежемесячно до 5 числа. Оплата производится переводом.",
        "Домашние животные допускаются только с письменного согласия арендодателя.",
        "Ремонт за счёт арендатора не производится.",
    ],
]
