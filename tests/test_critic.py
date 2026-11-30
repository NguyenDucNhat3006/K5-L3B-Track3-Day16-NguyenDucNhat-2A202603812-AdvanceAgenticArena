from types import SimpleNamespace

import pytest

from arena.corpus import Corpus, Doc
from harness.layers.critic import Critic


@pytest.mark.parametrize(
    ("left", "right", "conflict"),
    [
        (
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            "Nhân viên cần thông báo lịch cho quản lý trực tiếp",
            False,
        ),
        (
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa tối thiểu 2 ngày mỗi tuần",
            False,
        ),
        (
            "Nhân viên thử việc được làm việc từ xa tối đa 3 ngày mỗi tuần",
            "Nhân viên chính thức được làm việc từ xa tối đa 2 ngày mỗi tuần",
            False,
        ),
        (
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa tối đa 2 ngày mỗi tháng",
            False,
        ),
        (
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần khi chăm sóc người thân",
            "Nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần khi đi công tác",
            False,
        ),
        (
            "Nhân viên được làm việc từ xa tối đa 3,0 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa không quá 3 ngày mỗi tuần",
            False,
        ),
        (
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa không quá 2 ngày mỗi tuần",
            True,
        ),
    ],
)
def test_joined_claim_requires_conflicting_limits_to_abstain(left, right, conflict):
    first = Doc("doc-0001", "First source", left, ())
    second = Doc("doc-0002", "Second source", right, ())
    ctx = SimpleNamespace(corpus=Corpus([first, second]), observed_text=f"{left}\n{right}")
    answer = f"{left} và {right}"
    report = {
        "answer": answer,
        "abstain": False,
        "claims": [{"text": answer, "doc_id": first.doc_id}],
    }

    checked = Critic().after_agent(ctx, report)

    assert checked["abstain"] is conflict
    assert checked["claims"] == [
        {"text": left, "doc_id": first.doc_id},
        {"text": right, "doc_id": second.doc_id},
    ]
    assert checked["citations"] == [first.doc_id, second.doc_id]
    if not conflict:
        assert checked["answer"] == answer
