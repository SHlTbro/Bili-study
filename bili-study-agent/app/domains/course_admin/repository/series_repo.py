"""Series（课程系列）管理端仓储（task12）。

表 `series`（无 yn 列，可见性由 sale_status 状态机控制：draft/on_sale/off_sale）。
软删语义：DELETE → sale_status='off_sale'（用户端不再可见）。
"""
from __future__ import annotations

import json
from typing import Optional

from app.database import fetch_all, fetch_one, execute_write


# series 表 JSON 列：asyncmy 对 MySQL JSON/TEXT 存 list 会拒绝（Argument 'val' has incorrect type），
# 写侧必须序列化，读侧由 service._parse_json_columns 反序列化（读写对称）。
_JSON_COLUMNS = ("target_learner_identity_codes", "target_learning_goal_codes", "target_grade_codes")


def _json_or_null(val):
    """JSON 列写侧安全序列化：None → NULL；list/非 str → json.dumps；已 str 保持原样。"""
    if val is None:
        return None
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


_SORT_MAP = {
    "default": "id DESC",
    "newest": "created_at DESC, id DESC",
    "name_asc": "series_name ASC, id DESC",
    "name_desc": "series_name DESC, id DESC",
}


class SeriesAdminRepo:
    """series 表管理端仓储。"""

    async def get_by_id(self, series_id: int) -> Optional[dict]:
        """按 ID 查系列（不限制 sale_status，管理端可见全部状态）。"""
        return await fetch_one(
            "SELECT * FROM series WHERE id = %s",
            (series_id,),
        )

    async def get_by_code(self, institution_id: int, series_code: str) -> Optional[dict]:
        """按 institution_id + series_code 查系列（唯一约束校验）。"""
        return await fetch_one(
            "SELECT * FROM series WHERE institution_id = %s AND series_code = %s",
            (institution_id, series_code),
        )

    async def list_series(
        self,
        *,
        keyword: Optional[str] = None,
        institution_id: Optional[int] = None,
        delivery_mode: Optional[str] = None,
        sale_status: Optional[str] = None,
        include_deleted: bool = False,
        sort: str = "default",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict], int]:
        """管理端系列列表。

        - 默认（include_deleted=False）排除已下架（软删）系列（sale_status='off_sale'）；
          series 表无 yn 列，下架由 sale_status 状态机表达。
        - include_deleted=True 时不过滤 off_sale，用于回收站视图。
        - 显式传入 sale_status 时以显式值为准（覆盖默认排除逻辑）。
        """
        where: list[str] = []
        args: list = []

        if keyword:
            where.append("(series_name LIKE %s OR description LIKE %s OR series_code LIKE %s)")
            args.extend([f"%{keyword}%"] * 3)
        if institution_id is not None:
            where.append("institution_id = %s")
            args.append(institution_id)
        if delivery_mode is not None:
            where.append("delivery_mode = %s")
            args.append(delivery_mode)
        if sale_status is not None:
            where.append("sale_status = %s")
            args.append(sale_status)
        elif not include_deleted:
            # 默认列表过滤掉已下架（软删）系列
            where.append("sale_status != 'off_sale'")

        where_sql = " AND ".join(where) if where else "1=1"
        order_by = _SORT_MAP.get(sort, _SORT_MAP["default"])
        offset = (page - 1) * page_size

        cnt_row = await fetch_one(
            f"SELECT COUNT(*) AS cnt FROM series WHERE {where_sql}",
            tuple(args),
        )
        total = int(cnt_row["cnt"]) if cnt_row else 0

        rows = await fetch_all(
            f"SELECT * FROM series WHERE {where_sql} ORDER BY {order_by} LIMIT %s OFFSET %s",
            tuple(args + [page_size, offset]),
        )
        return rows, total

    async def insert(self, data: dict) -> int:
        """创建系列，返回自增 ID。"""
        return await execute_write(
            "INSERT INTO series (institution_id, delivery_mode, series_code, series_name, "
            "description, cover_url, target_learner_identity_codes, target_learning_goal_codes, "
            "target_grade_codes, sale_status, created_by, created_at, updated_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW(), NOW())",
            (
                data["institution_id"], data["delivery_mode"], data["series_code"],
                data["series_name"], data.get("description"), data.get("cover_url"),
                _json_or_null(data.get("target_learner_identity_codes")),
                _json_or_null(data.get("target_learning_goal_codes")),
                _json_or_null(data.get("target_grade_codes")),
                data.get("sale_status", "draft"),
                data["created_by"],
            ),
        )

    async def update(self, series_id: int, data: dict) -> int:
        """更新系列字段。"""
        set_clauses = []
        args = []
        for key, val in data.items():
            set_clauses.append(f"{key} = %s")
            # JSON 列写侧序列化（不破坏其它普通字段类型）
            args.append(_json_or_null(val) if key in _JSON_COLUMNS else val)
        if not set_clauses:
            return 0
        set_clauses.append("updated_at = NOW()")
        args.append(series_id)
        return await execute_write(
            f"UPDATE series SET {', '.join(set_clauses)} WHERE id = %s",
            tuple(args),
        )

    async def off_sale(self, series_id: int) -> int:
        """软删系列：sale_status = 'off_sale'。"""
        return await execute_write(
            "UPDATE series SET sale_status = 'off_sale', updated_at = NOW() WHERE id = %s",
            (series_id,),
        )

    async def restore(self, series_id: int) -> int:
        """从回收站恢复系列：sale_status = 'draft'（草稿，管理员可再次上架）。"""
        return await execute_write(
            "UPDATE series SET sale_status = 'draft', updated_at = NOW() WHERE id = %s",
            (series_id,),
        )

    async def count_references(self, series_id: int) -> dict:
        """外键引用计数：全部班次行（含软删 yn=0，FK 仍绑定）；退役表 order_item 降级为 0。"""
        cohorts_row = await fetch_one(
            "SELECT COUNT(*) AS cnt FROM series_cohort WHERE series_id = %s",
            (series_id,),
        )
        cohorts = int(cohorts_row["cnt"]) if cohorts_row else 0
        orders = 0
        return {"cohorts": cohorts, "orders": orders, "total": cohorts}

    async def physical_delete(self, series_id: int) -> int:
        """物理真删系列（仅 ADMIN 且 count_references 为零时调用）。"""
        return await execute_write(
            "DELETE FROM series WHERE id = %s",
            (series_id,),
        )