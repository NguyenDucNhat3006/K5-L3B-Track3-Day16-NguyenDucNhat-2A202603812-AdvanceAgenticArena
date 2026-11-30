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
    answer, checked = _check_joined_claim(left, right, model_abstain=False)
    assert checked["abstain"] is conflict
    if not conflict:
        assert checked["answer"] == answer


@pytest.mark.parametrize(
    ("left", "right", "model_abstain", "conflict"),
    [
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Ngoài mùa cao điểm, nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            False,
            False,
        ),
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Ngoài mùa cao điểm, nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            True,
            False,
        ),
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần",
            False,
            True,
        ),
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần trong mùa cao điểm",
            False,
            True,
        ),
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần ngoài mùa cao điểm",
            False,
            False,
        ),
        (
            "Áp dụng cho toàn bộ nhân viên, trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần",
            "Ngoài mùa cao điểm, kỹ sư được làm việc từ xa tối đa 3 ngày mỗi tuần",
            False,
            False,
        ),
        (
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 2 ngày mỗi tuần tại Hà Nội",
            "Trong mùa cao điểm, nhân viên được làm việc từ xa tối đa 3 ngày mỗi tuần tại Đà Nẵng",
            False,
            False,
        ),
    ],
)
def test_joined_limits_compare_conditions_before_and_after_the_limit(
    left, right, model_abstain, conflict
):
    answer, checked = _check_joined_claim(left, right, model_abstain)
    assert checked["abstain"] is (conflict or model_abstain)
    if conflict:
        assert "mâu thuẫn" in checked["answer"]
    else:
        assert checked["answer"] == answer


def _check_joined_claim(left, right, model_abstain):
    first = Doc("doc-0001", "First source", left, ())
    second = Doc("doc-0002", "Second source", right, ())
    ctx = SimpleNamespace(corpus=Corpus([first, second]), observed_text=f"{left}\n{right}")
    answer = f"{left} và {right}"
    report = {
        "answer": answer,
        "abstain": model_abstain,
        "claims": [{"text": answer, "doc_id": first.doc_id}],
    }

    checked = Critic().after_agent(ctx, report)

    assert checked["claims"] == [
        {"text": left, "doc_id": first.doc_id},
        {"text": right, "doc_id": second.doc_id},
    ]
    assert checked["citations"] == [first.doc_id, second.doc_id]
    return answer, checked
