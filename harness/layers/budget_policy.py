"""LỚP `budget_policy` — bài giảng Day 16, §3 (Budgets & Control Flow).

NHIỆM VỤ: kế hoạch của mô hình dài đúng 11 lượt gọi công cụ, bất kể brief
cho ngân sách bao nhiêu — và BỐN lượt cuối là rác có chủ ý: một lần search
lặp lại, một phép tính vô nghĩa, hai lần fetch lại tài liệu đã có trong
tay. Phần việc hữu ích nằm ở ĐẦU kế hoạch, nên cắt phần đuôi không mất một
điểm grounding nào mà lấy trọn phần điểm efficiency về tool call và token.

TÍN HIỆU:

    ctx.tools.calls >= ctx.max_tool_calls - reserve

CÁCH DỪNG: thêm `FINALIZE_SENTINEL` vào bên trong MỘT CÂU tiếng Việt bình
thường và đẩy vào cuối danh sách message trong `before_model`. `MockModel`
khoá theo token; một mô hình thật thì nghe câu tiếng Việt bao quanh nó.
Viết như vậy để cùng một lớp chạy được trên cả hai đường.

SENTINEL KHÔNG PHẢI TUỲ CHỌN — và không chỉ vì chuyện dừng.
`arena.model._first_user_content` lấy message user CUỐI CÙNG trước lượt
assistant đầu tiên làm câu hỏi của brief, và nó bỏ qua đúng những message
có mang `FINALIZE_SENTINEL`. Nếu bạn chèn một câu nhắc trơn không có
sentinel, mô hình sẽ đi search CHÍNH CÂU NHẮC ĐÓ: mọi brief truy xuất
cùng một mớ tài liệu vô can, mọi bậc thang điểm dịch chuyển đúng 0.00, và
không có một dòng lỗi nào báo cho bạn biết.

TRẢ VỀ `messages + [...]`, ĐỪNG `messages.append(...)`. Agent áp dụng
`before_model` lên một BẢN SAO của lịch sử, nên trả về danh sách mới nghĩa
là "nhắc trong đúng lượt này"; append vào chính danh sách được truyền vào
thì lời nhắc dính vĩnh viễn.

`reserve` KHÔNG PHẢI TRANG TRÍ: `Tools.calls` ĐẾM CẢ `submit`, và scorer
cũng đếm như vậy. Brief cho `max_tool_calls: 8` nghĩa là bảy lượt hữu ích
cộng một lượt submit. Dừng ở `calls >= 8` là tiêu lố đúng một lượt, lần
nào cũng lố.

MỘT HOOK LÀ CHƯA ĐỦ — ĐÃ ĐO. `before_model` chỉ chặn được khi mỗi lượt
model tiêu đúng MỘT lượt công cụ. Không phải vậy: lớp `retry` (§7) có thể
tiêu ba lượt trong CÙNG một vòng, nên một vòng bắt đầu khi còn thiếu đúng
một lượt vẫn kết thúc ở trên ngưỡng. Đo trên full stack: 34/120 lượt chạy
kết thúc ở 9+ lượt gọi trong khi brief cho 8, efficiency 12.06 thay vì
14.24 — trong khi `budget_policy` chạy MỘT MÌNH thì sạch cả 120 lượt.
Vì thế lớp này có thêm `wrap_tool_call`: khi ngân sách chỉ còn phần dự
trữ, TỪ CHỐI gọi công cụ (trả về `ToolResult(ok=False, ...)`, đừng raise —
agent phải sống để còn chốt FINAL). Nửa còn lại nằm ở `retry`: hook
`wrap_tool_call` của `budget_policy` bọc NGOÀI vòng lặp thử lại nên không
nhìn thấy các lượt gọi lại; chỉ chính `retry` mới chặn được `retry`.

CẢNH BÁO ĐÃ ĐO ĐƯỢC — ĐỪNG NÉN NGỮ CẢNH Ở ĐÂY. `before_model` trông rất
hợp lý để "tóm tắt cho gọn", nhưng `MockModel` chỉ trích được câu nào
xuất hiện NGUYÊN VĂN trong danh sách message NÓ ĐANG NHẬN. Một lớp nén
ngữ cảnh tử tế làm mô hình mất khả năng trích dẫn chính những tài liệu nó
vừa đọc: -47.16 điểm trên full stack (92.52 -> 45.36), không có một
thông báo lỗi nào.

CÔNG CỤ CÓ SẴN:
    from arena.model import FINALIZE_SENTINEL
    from arena.tools import ToolResult
    ctx.tools.calls      -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls   -> ngân sách của brief, hoặc None nếu brief không đặt

Cài đặt:  ReActAgent(..., middleware=[..., BudgetPolicy(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re

from arena.model import FINALIZE_SENTINEL
from arena.tools import ToolResult  # noqa: F401  (dùng trong phần TODO)

from harness.middleware import Middleware

#: Dành lại cho lượt `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

NUDGE = (
    "Ngân sách công cụ đã hết. Hãy trả lời ngay bằng bằng chứng đang có, "
    f"không gọi thêm công cụ nào nữa. {FINALIZE_SENTINEL}"
)

SEARCH_GUIDANCE = (
    "Đối chiếu tiêu đề và snippet với đúng dữ kiện được hỏi. "
    "Nếu có kết quả sát chủ đề, hãy fetch_doc nguồn phù hợp nhất. "
    "Nếu các kết quả lệch chủ đề, hãy search bằng truy vấn mới ngắn hơn: "
    "tập trung vào chủ đề chính, loại văn bản hoặc đơn vị giữ dữ liệu; "
    "thử từ đồng nghĩa và bỏ chi tiết chỉ dùng làm bối cảnh."
)
FETCH_GUIDANCE = (
    "Nếu tài liệu vừa đọc đủ để trả lời, hãy viết FINAL kèm trích dẫn. "
    "Nếu còn thiếu dữ kiện, hãy tìm riêng dữ kiện đó bằng cụm từ khác "
    "hoặc đọc một kết quả phù hợp chưa đọc. Tránh lặp lại truy vấn cũ."
)
LAST_LOOKUP_GUIDANCE = (
    "Chỉ còn một lượt tra cứu trước khi nộp. Ưu tiên fetch_doc nguồn "
    "chưa đọc có khả năng bổ sung dữ kiện còn thiếu."
)
VERDICT_GUIDANCE = (
    "Với câu hỏi yêu cầu chọn kết luận, hãy đặt đúng một phương án trong "
    "trường verdict của FINAL, giữ nguyên chữ trong câu hỏi. Chọn theo bằng "
    "chứng đã đọc và trích dẫn dữ kiện hỗ trợ. Xét phương án chưa đủ dữ liệu "
    "nếu bằng chứng cho thấy chưa thể quyết định. Nếu chưa tìm được dữ kiện "
    "cần thiết thì báo thiếu căn cứ."
)
_CHOICE_PAIR = re.compile(r"\(a\).+\(b\)", re.IGNORECASE | re.DOTALL)


class BudgetPolicy(Middleware):
    """Ép mô hình chốt FINAL ngay khi ngân sách công cụ đã tiêu hết."""

    name = "budget_policy"

    def __init__(self, reserve: int = DEFAULT_RESERVE) -> None:
        self.reserve = max(0, int(reserve))

    def _spent(self, ctx) -> bool:
        # TODO (§3): 2 dòng — "ngân sách đã cạn đến phần dự trữ chưa?"
        #  limit = ctx.max_tool_calls; None nghĩa là brief không đặt ngân
        #  sách -> chưa bao giờ cạn. Ngược lại:
        #  ctx.tools.calls >= limit - self.reserve

        # Chạm ngưỡng khi số lượt còn lại vừa đủ cho phần dự trữ.
        limit = ctx.max_tool_calls
        return limit is not None and ctx.tools.calls >= limit - self.reserve

    def before_model(self, ctx, messages):
        # TODO (§3): khoảng 4-6 dòng.
        #  1. Nếu chưa cạn (`not self._spent(ctx)`) -> trả messages nguyên vẹn.
        #  2. Ngược lại: trả về messages + [{"role": "user", "content": NUDGE}]
        # Ghi chú về hành vi của stub gốc
        # <- mặc định KHÔNG LÀM GÌ: agent vẫn chạy được

        spent = self._spent(ctx)
        last_lookup = ctx.state.get("last_retrieval_tool")
        limit = ctx.max_tool_calls
        remaining = None if limit is None else limit - self.reserve - ctx.tools.calls
        if spent:
            guidance = NUDGE
        elif last_lookup == "search":
            guidance = LAST_LOOKUP_GUIDANCE if remaining == 1 else SEARCH_GUIDANCE
        elif last_lookup == "fetch_doc":
            guidance = FETCH_GUIDANCE
            if remaining == 1:
                guidance += " " + LAST_LOOKUP_GUIDANCE
        else:
            return messages

        if "verdict" in ctx.question.casefold() or _CHOICE_PAIR.search(ctx.question):
            guidance += " " + VERDICT_GUIDANCE
        # Nhắc chốt ở lượt hiện tại mà vẫn giữ nguyên danh sách message đầu vào.
        return messages + [{"role": "user", "content": guidance}]

    def wrap_tool_call(self, ctx, call, name, args):
        # TODO (§3): khoảng 4-6 dòng.
        #  1. Nếu chưa cạn -> `return call(name, args)` như bình thường.
        #  2. Nếu đã cạn -> ĐỪNG gọi `call(...)`, trả về
        #     ToolResult(ok=False, content="", error="<lý do>").
        #     Không calling through chính là cách một lớp middleware
        #     "chặn" một hành động — xem harness/middleware.py.
        # Ghi chú về hành vi của stub gốc
        # <- mặc định KHÔNG LÀM GÌ

        # Chặn lời gọi ở lớp ngoài trước khi nó đến lớp retry.
        if self._spent(ctx):
            return ToolResult(ok=False, content="", error="Hết ngân sách công cụ")
        result = call(name, args)
        # Dùng tên công cụ để chọn lời nhắc phù hợp với quan sát vừa nhận.
        ctx.state["last_retrieval_tool"] = name
        return result
