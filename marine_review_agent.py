#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
船舶 / 水下装备工程设计与仿真审查 Agent
Marine & Underwater Equipment Engineering Design / Simulation Review Agent

特点：
1. 单文件可运行，无 API Key 也能用规则引擎完成初步审查。
2. 可选接入 OpenAI / DeepSeek 等 OpenAI-compatible API 做专家文本增强。
3. 覆盖：水动力载荷估算、面板法向载荷/摩擦载荷估算、静水压差、圆柱阻力、压杆稳定性、有限元/CFD 审查清单、风险分级、Markdown 报告。
4. 适合作为“工程设计与仿真审查 Agent”的骨架；不是船级社最终认证工具。

安装可选依赖：
    pip install openai

环境变量示例：
    # OpenAI
    set OPENAI_API_KEY=你的key
    set MARINE_AGENT_PROVIDER=openai
    set MARINE_AGENT_MODEL=gpt-5.2

    # DeepSeek，DeepSeek 官方接口兼容 OpenAI 风格 SDK
    set DEEPSEEK_API_KEY=你的key
    set MARINE_AGENT_PROVIDER=deepseek
    set MARINE_AGENT_MODEL=deepseek-v4-flash

运行示例：
    python marine_review_agent.py --example
    python marine_review_agent.py --case case.json --out report.md
    python marine_review_agent.py --text "8.6m圆柱体，水下20节轴向运动，侧面2m*15m面板，与流向30度，深度300m，内部常压" --llm

case.json 示例：
{
  "project_name": "水下圆柱体侧面面板审查",
  "equipment_type": "underwater_vehicle",
  "water_depth_m": 300,
  "seawater_density_kg_m3": 1025,
  "speed_kn": 20,
  "cylinder_diameter_m": 8.6,
  "cylinder_length_m": 20,
  "panel_width_m": 2,
  "panel_length_m": 15,
  "panel_angle_deg": 30,
  "internal_pressure_mpa": 0.101,
  "external_pressure_mpa": null,
  "material_yield_mpa": 355,
  "material_E_gpa": 206,
  "member_length_m": 1.8,
  "rod_diameter_mm": 90,
  "axial_load_ton": 20,
  "end_condition_k": 1.0,
  "impact_factor": 1.5,
  "notes": "初步方案审查"
}

免责声明：
- 本 Agent 输出为工程初算和审查意见，不替代规范计算书、船级社审查、试验验证或注册工程师签章。
- 关键结构必须使用经验证的 FEA/CFD 模型、材料实测数据、疲劳谱、腐蚀裕量、制造公差和安全系数复核。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import textwrap
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# 基础数据结构
# =============================================================================


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class Finding:
    title: str
    severity: Severity
    description: str
    recommendation: str
    basis: str = "规则引擎 / 工程经验"


@dataclass
class CalcItem:
    name: str
    value: float
    unit: str
    formula: str
    note: str = ""


@dataclass
class EngineeringCase:
    project_name: str = "未命名船舶/水下装备审查项目"
    equipment_type: str = "underwater_equipment"

    # 环境与运动
    seawater_density_kg_m3: float = 1025.0
    seawater_dynamic_viscosity_pa_s: float = 1.08e-3
    gravity_m_s2: float = 9.80665
    water_depth_m: Optional[float] = None
    speed_m_s: Optional[float] = None
    speed_kn: Optional[float] = None

    # 几何
    cylinder_diameter_m: Optional[float] = None
    cylinder_length_m: Optional[float] = None
    frontal_area_m2: Optional[float] = None
    panel_width_m: Optional[float] = None
    panel_length_m: Optional[float] = None
    panel_area_m2: Optional[float] = None
    panel_angle_deg: float = 0.0  # 面板平面与来流方向夹角；0°=平行掠流，90°=正对来流

    # 压力
    internal_pressure_mpa: Optional[float] = None
    external_pressure_mpa: Optional[float] = None

    # 材料与杆件
    material_yield_mpa: Optional[float] = None
    material_E_gpa: Optional[float] = None
    material_density_kg_m3: Optional[float] = None
    corrosion_allowance_mm: float = 0.0
    member_length_m: Optional[float] = None
    rod_diameter_mm: Optional[float] = None
    tube_outer_diameter_mm: Optional[float] = None
    tube_inner_diameter_mm: Optional[float] = None
    axial_load_ton: Optional[float] = None
    end_condition_k: float = 1.0
    impact_factor: float = 1.0

    # 仿真与审查
    analysis_type: str = "concept_review"
    standard_targets: List[str] = field(default_factory=lambda: ["CCS", "DNV", "ABS", "ISO"])
    notes: str = ""

    def normalize(self) -> "EngineeringCase":
        """补齐派生字段。"""
        if self.speed_m_s is None and self.speed_kn is not None:
            self.speed_m_s = Unit.kn_to_mps(self.speed_kn)
        if self.speed_kn is None and self.speed_m_s is not None:
            self.speed_kn = Unit.mps_to_kn(self.speed_m_s)
        if self.panel_area_m2 is None and self.panel_width_m and self.panel_length_m:
            self.panel_area_m2 = self.panel_width_m * self.panel_length_m
        if self.external_pressure_mpa is None and self.water_depth_m is not None:
            self.external_pressure_mpa = Hydrostatics.pressure_mpa_at_depth(
                self.water_depth_m,
                rho=self.seawater_density_kg_m3,
                g=self.gravity_m_s2,
                include_atmosphere=True,
            )
        if self.frontal_area_m2 is None and self.cylinder_diameter_m and self.cylinder_length_m:
            # 对横流圆柱可用投影面积 D*L；对轴向运动不是正面投影，仅作为保守横流审查项。
            self.frontal_area_m2 = self.cylinder_diameter_m * self.cylinder_length_m
        return self


@dataclass
class ReviewResult:
    case: EngineeringCase
    calculations: List[CalcItem] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    simulation_plan: List[str] = field(default_factory=list)
    load_cases: List[str] = field(default_factory=list)
    llm_commentary: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


# =============================================================================
# 单位换算与基础公式
# =============================================================================


class Unit:
    @staticmethod
    def kn_to_mps(kn: float) -> float:
        return kn * 0.514444

    @staticmethod
    def mps_to_kn(mps: float) -> float:
        return mps / 0.514444

    @staticmethod
    def ton_force_to_newton(tf: float, g: float = 9.80665) -> float:
        # 工程中“吨力”按 metric ton-force 处理
        return tf * 1000.0 * g

    @staticmethod
    def n_to_ton_force(n: float, g: float = 9.80665) -> float:
        return n / (1000.0 * g)

    @staticmethod
    def mpa_to_pa(mpa: float) -> float:
        return mpa * 1e6

    @staticmethod
    def pa_to_mpa(pa: float) -> float:
        return pa / 1e6

    @staticmethod
    def gpa_to_pa(gpa: float) -> float:
        return gpa * 1e9

    @staticmethod
    def mm_to_m(mm: float) -> float:
        return mm / 1000.0


class Hydrostatics:
    @staticmethod
    def pressure_pa_at_depth(
        depth_m: float,
        rho: float = 1025.0,
        g: float = 9.80665,
        include_atmosphere: bool = True,
    ) -> float:
        p = rho * g * depth_m
        if include_atmosphere:
            p += 101325.0
        return p

    @staticmethod
    def pressure_mpa_at_depth(
        depth_m: float,
        rho: float = 1025.0,
        g: float = 9.80665,
        include_atmosphere: bool = True,
    ) -> float:
        return Unit.pa_to_mpa(
            Hydrostatics.pressure_pa_at_depth(depth_m, rho, g, include_atmosphere)
        )

    @staticmethod
    def differential_pressure_mpa(external_mpa: Optional[float], internal_mpa: Optional[float]) -> Optional[float]:
        if external_mpa is None or internal_mpa is None:
            return None
        return external_mpa - internal_mpa


class Hydrodynamics:
    @staticmethod
    def dynamic_pressure_pa(rho: float, speed_m_s: float) -> float:
        return 0.5 * rho * speed_m_s**2

    @staticmethod
    def reynolds_number(rho: float, speed_m_s: float, characteristic_length_m: float, mu: float) -> float:
        if mu <= 0:
            return float("nan")
        return rho * speed_m_s * characteristic_length_m / mu

    @staticmethod
    def flat_plate_turbulent_cf(re: float) -> float:
        """ITTC-1957 类似摩擦线：Cf = 0.075/(log10(Re)-2)^2。"""
        if re <= 0 or math.isnan(re):
            return float("nan")
        if re < 1e5:
            # 层流近似，给出下限估计
            return 1.328 / math.sqrt(re)
        return 0.075 / ((math.log10(re) - 2.0) ** 2)

    @staticmethod
    def cylinder_drag_coefficient_crossflow(re: float) -> float:
        """
        横流圆柱阻力系数粗估。实际与粗糙度、端部效应、雷诺数、来流湍流度关系很大。
        用于初审保守量级判断，不用于最终设计。
        """
        if re <= 0 or math.isnan(re):
            return 1.2
        if re < 1.0:
            return 24.0 / re
        if re < 1e3:
            return 1.2
        if re < 2e5:
            return 1.1
        if re < 1e6:
            return 0.35  # drag crisis 区域可能降低
        return 0.7  # 高 Re 粗糙实际工程取值通常回升，给保守中间值

    @staticmethod
    def drag_force_n(q_pa: float, cd: float, area_m2: float) -> float:
        return q_pa * cd * area_m2


class Structural:
    @staticmethod
    def solid_round_area_m2(diameter_m: float) -> float:
        return math.pi * diameter_m**2 / 4.0

    @staticmethod
    def tube_area_m2(outer_d_m: float, inner_d_m: float) -> float:
        return math.pi * (outer_d_m**2 - inner_d_m**2) / 4.0

    @staticmethod
    def solid_round_I_m4(diameter_m: float) -> float:
        return math.pi * diameter_m**4 / 64.0

    @staticmethod
    def tube_I_m4(outer_d_m: float, inner_d_m: float) -> float:
        return math.pi * (outer_d_m**4 - inner_d_m**4) / 64.0

    @staticmethod
    def radius_of_gyration_m(I_m4: float, area_m2: float) -> float:
        if area_m2 <= 0:
            return float("nan")
        return math.sqrt(I_m4 / area_m2)

    @staticmethod
    def euler_buckling_load_n(E_pa: float, I_m4: float, length_m: float, k: float = 1.0) -> float:
        le = k * length_m
        if le <= 0:
            return float("nan")
        return (math.pi**2 * E_pa * I_m4) / (le**2)

    @staticmethod
    def axial_stress_pa(force_n: float, area_m2: float) -> float:
        if area_m2 <= 0:
            return float("nan")
        return force_n / area_m2

    @staticmethod
    def johnson_critical_stress_pa(E_pa: float, fy_pa: float, slenderness: float) -> float:
        """
        Johnson 抛物线近似：sigma_cr = Fy * [1 - Fy/(4*pi^2*E) * (KL/r)^2]
        仅作细长比中等时的保守过渡估计。
        """
        if slenderness <= 0:
            return float("nan")
        val = fy_pa * (1.0 - fy_pa * slenderness**2 / (4.0 * math.pi**2 * E_pa))
        return max(0.0, val)


# =============================================================================
# 输入解析
# =============================================================================


class CaseParser:
    """支持 JSON 与自然语言关键参数提取。"""

    @staticmethod
    def from_json_file(path: str | Path) -> EngineeringCase:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return EngineeringCase(**data).normalize()

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> EngineeringCase:
        valid = {f.name for f in dataclasses.fields(EngineeringCase)}
        cleaned = {k: v for k, v in data.items() if k in valid}
        return EngineeringCase(**cleaned).normalize()

    @staticmethod
    def from_text(text: str) -> EngineeringCase:
        """中文工程描述的轻量解析，复杂项目建议使用 JSON。"""
        case = EngineeringCase(notes=text)

        # 速度：20节 / 3 kn / 5m/s
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:节|kn|knot|knots)", text, re.I)
        if m:
            case.speed_kn = float(m.group(1))
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:m/s|米每秒|米/秒)", text, re.I)
        if m:
            case.speed_m_s = float(m.group(1))

        # 深度：300m / 300米
        m = re.search(r"(?:深度|水深|下潜深度)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)", text, re.I)
        if m and any(key in text for key in ["深度", "水深", "下潜"]):
            case.water_depth_m = float(m.group(1))

        # 圆柱直径：8.6m圆柱 / 直径8.6m
        m = re.search(r"(?:直径|外径|圆柱体直径)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)\s*(?:的)?圆柱", text, re.I)
        if m:
            case.cylinder_diameter_m = float(m.group(1))
        m = re.search(r"(?:直径|外径)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)", text, re.I)
        if m:
            case.cylinder_diameter_m = float(m.group(1))

        # 面板 2m*15m / 2米×15米
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)?\s*[xX×*]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)?\s*(?:面板|板)", text, re.I)
        if m:
            case.panel_width_m = float(m.group(1))
            case.panel_length_m = float(m.group(2))

        # 角度：30度
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|度)", text)
        if m:
            case.panel_angle_deg = float(m.group(1))

        # 内压/外压 MPa
        m = re.search(r"内(?:部)?(?:压力|压)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:mpa|MPa|兆帕)", text)
        if m:
            case.internal_pressure_mpa = float(m.group(1))
        elif "内部常压" in text or "内常压" in text:
            case.internal_pressure_mpa = 0.101

        m = re.search(r"外(?:部)?(?:压力|压)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:mpa|MPa|兆帕)", text)
        if m:
            case.external_pressure_mpa = float(m.group(1))

        # 杆件
        m = re.search(r"(?:活塞杆|杆|圆杆)(?:直径)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:mm|毫米)", text, re.I)
        if m:
            case.rod_diameter_mm = float(m.group(1))
        m = re.search(r"(?:长度|长)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:m|米)", text, re.I)
        if m and ("杆" in text or "油缸" in text):
            case.member_length_m = float(m.group(1))
        m = re.search(r"(?:承载|载荷|压力|轴力)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:t|吨)", text, re.I)
        if m:
            case.axial_load_ton = float(m.group(1))

        return case.normalize()


# =============================================================================
# 规则工具：计算、审查、仿真计划
# =============================================================================


class LoadCalculator:
    def calculate(self, case: EngineeringCase) -> List[CalcItem]:
        case.normalize()
        calcs: List[CalcItem] = []

        if case.speed_m_s is not None:
            q = Hydrodynamics.dynamic_pressure_pa(case.seawater_density_kg_m3, case.speed_m_s)
            calcs.append(CalcItem(
                "动压 q",
                q,
                "Pa",
                "q = 0.5 * rho * V^2",
                f"V = {case.speed_m_s:.3f} m/s，rho = {case.seawater_density_kg_m3:.1f} kg/m³",
            ))
            calcs.append(CalcItem(
                "动压 q",
                Unit.pa_to_mpa(q),
                "MPa",
                "q_MPa = q / 1e6",
                "仅为速度动压，不等于所有方向上的法向压差。",
            ))

            # 面板法向载荷：按面板相对来流的夹角估算。
            # 这里定义 panel_angle_deg 为面板平面与来流方向夹角；0° = 完全平行掠流，90° = 正对来流。
            # 法向压力近似 Cp * q * sin^2(theta)。
            if case.panel_area_m2:
                theta = math.radians(case.panel_angle_deg)
                cp = 1.0
                normal_pressure = cp * q * (math.sin(theta) ** 2)
                normal_force = normal_pressure * case.panel_area_m2
                calcs.append(CalcItem(
                    "面板迎角法向压力估算",
                    normal_pressure,
                    "Pa",
                    "p_n ≈ Cp * q * sin²(theta)",
                    "theta 为面板平面与来流夹角；平行掠流 theta=0 时法向动压近似为 0，只剩摩擦和局部分离压力。",
                ))
                calcs.append(CalcItem(
                    "面板迎角法向力估算",
                    normal_force,
                    "N",
                    "F_n = p_n * A_panel",
                    f"A_panel = {case.panel_area_m2:.3f} m²",
                ))
                calcs.append(CalcItem(
                    "面板迎角法向力估算",
                    Unit.n_to_ton_force(normal_force, case.gravity_m_s2),
                    "tf",
                    "tf = N/(1000*g)",
                    "吨力仅用于工程直观表达。",
                ))

                # 平板摩擦剪力
                L = case.panel_length_m or math.sqrt(case.panel_area_m2)
                re_l = Hydrodynamics.reynolds_number(
                    case.seawater_density_kg_m3,
                    case.speed_m_s,
                    L,
                    case.seawater_dynamic_viscosity_pa_s,
                )
                cf = Hydrodynamics.flat_plate_turbulent_cf(re_l)
                shear = cf * q
                shear_force = shear * case.panel_area_m2
                calcs.append(CalcItem(
                    "面板沿流摩擦系数 Cf",
                    cf,
                    "-",
                    "Cf ≈ 0.075/(log10(Re)-2)^2",
                    f"Re_L = {re_l:.3e}，粗糙、开孔、边缘台阶会明显改变结果。",
                ))
                calcs.append(CalcItem(
                    "面板沿流摩擦剪力",
                    shear_force,
                    "N",
                    "F_tau = Cf * q * A_panel",
                    "平行掠流时主要是剪切阻力和局部分离/缝隙诱导压力，不是 q 全部作为法向压力。",
                ))

            # 圆柱横流阻力估算
            if case.cylinder_diameter_m and case.frontal_area_m2:
                re_d = Hydrodynamics.reynolds_number(
                    case.seawater_density_kg_m3,
                    case.speed_m_s,
                    case.cylinder_diameter_m,
                    case.seawater_dynamic_viscosity_pa_s,
                )
                cd = Hydrodynamics.cylinder_drag_coefficient_crossflow(re_d)
                drag = Hydrodynamics.drag_force_n(q, cd, case.frontal_area_m2)
                calcs.append(CalcItem(
                    "圆柱横流雷诺数 Re_D",
                    re_d,
                    "-",
                    "Re = rho * V * D / mu",
                    "若实际为轴向运动，此项是横流保守审查工况，不代表轴向阻力。",
                ))
                calcs.append(CalcItem(
                    "圆柱横流阻力系数 Cd 粗估",
                    cd,
                    "-",
                    "Cd = f(Re)，工程粗估",
                    "最终应由模型试验或 CFD 修正。",
                ))
                calcs.append(CalcItem(
                    "圆柱横流阻力粗估",
                    drag,
                    "N",
                    "F_D = q * Cd * A_proj",
                    f"A_proj = {case.frontal_area_m2:.3f} m²",
                ))

        # 静水压差
        dp = Hydrostatics.differential_pressure_mpa(case.external_pressure_mpa, case.internal_pressure_mpa)
        if case.external_pressure_mpa is not None:
            calcs.append(CalcItem(
                "外部绝对压力",
                case.external_pressure_mpa,
                "MPa",
                "p_ext = rho*g*h + p_atm 或用户输入",
                "若规范采用表压，需统一压力基准。",
            ))
        if dp is not None:
            calcs.append(CalcItem(
                "内外压差",
                dp,
                "MPa",
                "Delta_p = p_ext - p_int",
                "正值表示外压大于内压，应重点审查壳体屈曲、密封、舱壁和窗口。",
            ))
            if case.panel_area_m2:
                pressure_force = Unit.mpa_to_pa(dp) * case.panel_area_m2
                calcs.append(CalcItem(
                    "压差作用在面板上的合力",
                    pressure_force,
                    "N",
                    "F = Delta_p * A_panel",
                    "这是法向压力合力，与速度诱导动压载荷不同。",
                ))
                calcs.append(CalcItem(
                    "压差作用在面板上的合力",
                    Unit.n_to_ton_force(pressure_force, case.gravity_m_s2),
                    "tf",
                    "tf = N/(1000*g)",
                    "静水压差通常远大于平行掠流动压法向载荷。",
                ))

        # 压杆稳定性
        if case.rod_diameter_mm and case.member_length_m and case.material_E_gpa:
            d = Unit.mm_to_m(case.rod_diameter_mm - 2.0 * case.corrosion_allowance_mm)
            d = max(d, 1e-6)
            A = Structural.solid_round_area_m2(d)
            I = Structural.solid_round_I_m4(d)
            E = Unit.gpa_to_pa(case.material_E_gpa)
            pcr = Structural.euler_buckling_load_n(E, I, case.member_length_m, case.end_condition_k)
            r = Structural.radius_of_gyration_m(I, A)
            slenderness = case.end_condition_k * case.member_length_m / r if r > 0 else float("nan")
            calcs.append(CalcItem(
                "圆杆截面积",
                A,
                "m²",
                "A = pi*d²/4",
                f"有效直径 d = {d:.4f} m，已考虑腐蚀裕量。",
            ))
            calcs.append(CalcItem(
                "圆杆惯性矩",
                I,
                "m⁴",
                "I = pi*d⁴/64",
                "按实心圆杆估算。",
            ))
            calcs.append(CalcItem(
                "压杆细长比",
                slenderness,
                "-",
                "lambda = K*L/r",
                "r = sqrt(I/A)。",
            ))
            calcs.append(CalcItem(
                "Euler 临界载荷",
                pcr,
                "N",
                "Pcr = pi²*E*I/(K*L)²",
                "适合细长杆弹性屈曲初估。端部间隙、偏心、侧向力会显著降低承载。",
            ))
            calcs.append(CalcItem(
                "Euler 临界载荷",
                Unit.n_to_ton_force(pcr, case.gravity_m_s2),
                "tf",
                "tf = N/(1000*g)",
                "吨力仅用于工程直观表达。",
            ))

            if case.axial_load_ton:
                load_n = Unit.ton_force_to_newton(case.axial_load_ton, case.gravity_m_s2) * case.impact_factor
                sigma = Structural.axial_stress_pa(load_n, A)
                calcs.append(CalcItem(
                    "设计轴向压力",
                    load_n,
                    "N",
                    "P_design = ton_force*1000*g*impact_factor",
                    f"输入载荷 {case.axial_load_ton:.3f} tf，冲击系数 {case.impact_factor:.3f}",
                ))
                calcs.append(CalcItem(
                    "轴向压应力",
                    Unit.pa_to_mpa(sigma),
                    "MPa",
                    "sigma = P/A",
                    "未计偏心弯矩。",
                ))
                if case.material_yield_mpa:
                    fy = Unit.mpa_to_pa(case.material_yield_mpa)
                    johnson = Structural.johnson_critical_stress_pa(E, fy, slenderness)
                    calcs.append(CalcItem(
                        "Johnson 临界应力估算",
                        Unit.pa_to_mpa(johnson),
                        "MPa",
                        "sigma_cr = Fy * [1 - Fy/(4*pi²*E)*(KL/r)²]",
                        "仅作中等细长比过渡估计。",
                    ))

        return calcs


class RuleReviewer:
    def review(self, case: EngineeringCase, calcs: List[CalcItem]) -> List[Finding]:
        findings: List[Finding] = []
        c = {item.name: item for item in calcs}

        # 基础完整性
        required = [
            (case.speed_m_s, "运动速度"),
            (case.water_depth_m or case.external_pressure_mpa, "水深或外压"),
            (case.material_yield_mpa, "材料屈服强度"),
        ]
        missing = [name for val, name in required if val is None]
        if missing:
            findings.append(Finding(
                "输入参数不完整",
                Severity.MEDIUM,
                "缺少：" + "、".join(missing) + "。当前结果只能作为非常粗略的概念审查。",
                "补充设计深度、外压/内压、材料牌号、焊缝等级、厚度、边界条件、制造公差和安全系数。",
            ))

        # 动压与静压比例
        q_mpa = self._find_value(calcs, "动压 q", "MPa")
        dp_mpa = self._find_value(calcs, "内外压差", "MPa")
        if q_mpa is not None and dp_mpa is not None:
            ratio = q_mpa / abs(dp_mpa) if abs(dp_mpa) > 1e-9 else float("inf")
            if ratio < 0.1:
                findings.append(Finding(
                    "静水压差主导面板法向载荷",
                    Severity.HIGH,
                    f"动压约 {q_mpa:.4f} MPa，内外压差约 {dp_mpa:.4f} MPa，动压/压差约 {ratio:.3f}。",
                    "面板、舱壁、密封和开口补强应优先按静水外压/压差进行强度与屈曲校核；速度载荷作为附加工况组合。",
                    "q=0.5rhoV² 与 Delta_p=p_ext-p_int 对比",
                ))

        # 平行掠流提示
        if case.panel_area_m2 and case.speed_m_s is not None:
            if abs(case.panel_angle_deg) < 5:
                findings.append(Finding(
                    "平行掠流不应把全部动压当作面板法向压力",
                    Severity.HIGH,
                    "面板与来流近似平行时，理想外流下法向动压载荷接近零，主要是壁面剪切、局部边缘分离、缝隙/台阶诱导压力和结构振动。",
                    "CFD 中应提取壁面 pressure 和 wall shear stress；结构载荷应区分法向压力与切向剪力，避免用 q*A 直接作为法向载荷。",
                    "边界层理论 / 压力与剪应力分解",
                ))
            elif 5 <= abs(case.panel_angle_deg) < 45:
                findings.append(Finding(
                    "小迎角面板存在局部分离和边缘压力集中风险",
                    Severity.MEDIUM,
                    f"当前面板夹角约 {case.panel_angle_deg:.1f}°，法向动压按 sin²(theta) 粗估，但边缘、铰链、加强筋可能产生局部峰值。",
                    "建议建立局部 CFD 或采用保守压力系数包络，结构 FEA 使用分布压力而非单一合力。",
                ))
            else:
                findings.append(Finding(
                    "面板迎流工况需要正压与冲击组合校核",
                    Severity.HIGH,
                    f"当前面板夹角约 {case.panel_angle_deg:.1f}°，法向动压成分显著。",
                    "建议按稳态阻力、加速附加质量、冲击/浪涌、误操作姿态进行组合工况。",
                ))

        # 压杆稳定性
        pcr_tf = self._find_value(calcs, "Euler 临界载荷", "tf")
        if pcr_tf is not None and case.axial_load_ton is not None:
            design_tf = case.axial_load_ton * case.impact_factor
            sf = pcr_tf / design_tf if design_tf > 0 else float("inf")
            if sf < 1.5:
                sev = Severity.CRITICAL if sf < 1.0 else Severity.HIGH
                findings.append(Finding(
                    "压杆稳定性安全裕度不足",
                    sev,
                    f"Euler 临界载荷约 {pcr_tf:.2f} tf，设计轴向压力约 {design_tf:.2f} tf，屈曲安全系数约 {sf:.2f}。",
                    "增大杆径或外筒导向长度，降低自由长度，改善端部铰接间隙，控制偏心距，并进行非线性屈曲/初始缺陷分析。",
                    "Euler 屈曲初算",
                ))
            else:
                findings.append(Finding(
                    "压杆稳定性初算通过但仍需偏心复核",
                    Severity.MEDIUM,
                    f"Euler 屈曲安全系数约 {sf:.2f}，但初算未考虑端部间隙、偏心弯矩、侧向流载和冲击。",
                    "补充二阶效应、P-Delta、铰耳间隙、导向套磨损、安装不同轴和疲劳校核。",
                ))

        # 高速水下流动 CFD 建议
        if case.speed_m_s and case.speed_m_s > 5:
            findings.append(Finding(
                "高速水下运动建议进行湍流和瞬态审查",
                Severity.MEDIUM,
                f"速度约 {case.speed_m_s:.2f} m/s（{case.speed_kn:.2f} kn），局部流动可能出现分离、涡激振动和附加质量效应。",
                "CFD 应至少做网格无关性、湍流模型敏感性、壁面 y+ 检查；结构侧应考虑流固耦合或保守动载放大。",
            ))

        # 压力基准
        if case.external_pressure_mpa is not None and case.internal_pressure_mpa is not None:
            findings.append(Finding(
                "压力基准需统一绝压/表压",
                Severity.MEDIUM,
                "外压由水深换算时通常含大气压；液压系统或舱内压力常用表压描述，混用会导致约 0.101 MPa 偏差。",
                "所有计算书和仿真载荷卡中明确 absolute/gauge pressure，必要时统一转为表压差。",
            ))

        # 船级社/规范审查提醒
        findings.append(Finding(
            "规范合规性不能仅靠经验公式确认",
            Severity.INFO,
            "当前规则引擎给出的是概念审查和危险点提示，不能替代 CCS/DNV/ABS/ISO 等规范条文逐项校核。",
            "建立规范条款矩阵：设计压力、试验压力、屈曲、疲劳、焊接、无损检测、材料追溯、腐蚀裕量、密封试验、极限/偶然工况。",
            "工程审查流程要求",
        ))

        return findings

    @staticmethod
    def _find_value(calcs: List[CalcItem], name: str, unit: str) -> Optional[float]:
        for item in calcs:
            if item.name == name and item.unit == unit:
                return item.value
        return None


class SimulationPlanner:
    def make_load_cases(self, case: EngineeringCase) -> List[str]:
        cases = [
            "LC-01 静水外压：设计水深下 p_ext - p_int，壳体/面板/舱壁屈曲与强度。",
            "LC-02 运营速度稳态流载：按实际航向、姿态和面板角度施加压力/剪力分布。",
            "LC-03 加速/减速附加质量：启动、急停、释放、回收或缆绳张紧瞬态。",
            "LC-04 误姿态/横流：侧向流、偏航、倾斜、涡激振动包络。",
            "LC-05 冲击载荷：碰撞、坐底、限位撞击、吊放冲击或波浪砰击。",
            "LC-06 制造与安装偏差：端部间隙、不同轴、初始弯曲、焊接残余应力。",
            "LC-07 试验压力：耐压、密封、泄漏、重复加压循环。",
            "LC-08 疲劳与腐蚀组合：海水腐蚀裕量、阴极保护、焊趾热点应力。",
        ]
        if case.axial_load_ton:
            cases.append("LC-09 作动器/油缸压杆：最大推力、偏心、耳轴/铰耳接触和二阶屈曲。")
        return cases

    def make_simulation_plan(self, case: EngineeringCase) -> List[str]:
        plan = [
            "几何清理：保留影响流场和应力集中的面板边缘、铰链、加强筋、开孔、焊趾；删除不影响结果的小倒角需说明依据。",
            "材料模型：至少包含弹性模量、泊松比、屈服强度、密度；关键件补充塑性曲线、焊缝折减、低温/海水环境折减。",
            "边界条件：区分真实铰接、滑移、接触、预紧、限位；避免把柔性支撑错误固定成全约束。",
            "压力载荷：明确表压/绝压；外压应按深度梯度或等效均布压力；舱内压力、液压压力和外压要组合。",
            "流体载荷：CFD 输出 pressure + wall shear stress，映射到结构网格；不要只用总阻力替代局部压力分布。",
            "网格策略：应力集中区至少 3~5 层单元跨越厚度或采用壳单元热点应力方法；CFD 近壁 y+ 与湍流模型匹配。",
            "接触审查：滑块、导轨、耳轴、销轴、限位块、密封槽必须检查接触压力、边缘压溃和磨损。",
            "稳定性：外压壳体做线性屈曲 + 非线性缺陷敏感性；压杆做二阶屈曲，考虑初弯曲和偏心。",
            "疲劳：焊接结构按热点应力或名义应力 S-N 曲线，载荷谱来自任务剖面、波浪、启停和振动。",
            "验证：用手算、规范公式、试验数据或已有项目对标；输出网格无关性、载荷平衡和反力核对。",
        ]
        return plan


# =============================================================================
# 可选 LLM 接口
# =============================================================================


class LLMClient:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        self.provider = (provider or os.getenv("MARINE_AGENT_PROVIDER") or "none").lower()
        self.model = model or os.getenv("MARINE_AGENT_MODEL")
        self.available = False
        self.client = None

        if self.provider in {"openai", "deepseek", "compatible"}:
            try:
                from openai import OpenAI  # type: ignore
            except Exception:
                self.available = False
                return

            if self.provider == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
                base_url = os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.deepseek.com"
                self.model = self.model or "deepseek-v4-flash"
            elif self.provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
                base_url = os.getenv("OPENAI_BASE_URL")
                self.model = self.model or "gpt-5.2"
            else:
                api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
                base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
                self.model = self.model or "gpt-5.2"

            if not api_key:
                self.available = False
                return

            kwargs: Dict[str, Any] = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            self.client = OpenAI(**kwargs)
            self.available = True

    def enhance_review(self, result: ReviewResult) -> Optional[str]:
        if not self.available or self.client is None:
            return None

        compact = {
            "case": asdict(result.case),
            "calculations": [asdict(x) for x in result.calculations[:30]],
            "findings": [asdict(x) for x in result.findings],
            "load_cases": result.load_cases,
        }
        system = (
            "你是资深船舶/水下装备工程设计与仿真审查专家。"
            "请基于给定初算和风险点，输出审查意见。"
            "必须区分静水压、动压、剪切应力、法向压力；"
            "不得把概念估算包装成最终认证结论；"
            "输出中文，结构清晰，给出下一步仿真与试验建议。"
        )
        user = "请对以下审查结果进行专家增强，指出关键风险、可能误区和下一步动作：\n" + json.dumps(compact, ensure_ascii=False)

        try:
            # 使用 Chat Completions，便于兼容 OpenAI-compatible 供应商。
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.2,
            )
            return resp.choices[0].message.content
        except Exception as exc:
            return f"LLM 增强失败：{exc}"


# =============================================================================
# 报告输出
# =============================================================================


class ReportWriter:
    @staticmethod
    def _fmt_value(v: float) -> str:
        if v is None or math.isnan(v):
            return "-"
        av = abs(v)
        if av >= 1e6 or (0 < av < 1e-3):
            return f"{v:.4e}"
        if av >= 100:
            return f"{v:.3f}"
        return f"{v:.6g}"

    def to_markdown(self, result: ReviewResult) -> str:
        case = result.case
        lines: List[str] = []
        lines.append(f"# {case.project_name}\n")
        lines.append(f"> 生成时间：{result.created_at}  ")
        lines.append("> 性质：船舶/水下装备工程设计与仿真初步审查报告  ")
        lines.append("> 免责声明：本报告为工程初算和审查建议，不替代船级社审查、规范计算书、试验验证或注册工程师签章。\n")

        lines.append("## 1. 输入摘要\n")
        input_rows = [
            ("装备类型", case.equipment_type),
            ("速度", f"{case.speed_m_s:.3f} m/s / {case.speed_kn:.3f} kn" if case.speed_m_s else "未提供"),
            ("水深", f"{case.water_depth_m:.3f} m" if case.water_depth_m is not None else "未提供"),
            ("外压", f"{case.external_pressure_mpa:.6g} MPa" if case.external_pressure_mpa is not None else "未提供"),
            ("内压", f"{case.internal_pressure_mpa:.6g} MPa" if case.internal_pressure_mpa is not None else "未提供"),
            ("圆柱直径", f"{case.cylinder_diameter_m:.3f} m" if case.cylinder_diameter_m else "未提供"),
            ("圆柱长度", f"{case.cylinder_length_m:.3f} m" if case.cylinder_length_m else "未提供"),
            ("面板尺寸/面积", self._panel_desc(case)),
            ("面板与来流夹角", f"{case.panel_angle_deg:.3f}°"),
            ("材料屈服", f"{case.material_yield_mpa:.3f} MPa" if case.material_yield_mpa else "未提供"),
            ("弹性模量", f"{case.material_E_gpa:.3f} GPa" if case.material_E_gpa else "未提供"),
            ("杆件", self._rod_desc(case)),
            ("目标规范", ", ".join(case.standard_targets)),
            ("备注", case.notes or "-"),
        ]
        lines.extend(self._markdown_table(["项目", "值"], input_rows))
        lines.append("")

        lines.append("## 2. 关键计算结果\n")
        if result.calculations:
            rows = []
            for item in result.calculations:
                rows.append((
                    item.name,
                    self._fmt_value(item.value),
                    item.unit,
                    item.formula,
                    item.note,
                ))
            lines.extend(self._markdown_table(["名称", "数值", "单位", "公式", "说明"], rows))
        else:
            lines.append("未能形成计算项，请补充输入参数。")
        lines.append("")

        lines.append("## 3. 审查发现与风险分级\n")
        if result.findings:
            order = {
                Severity.CRITICAL: 0,
                Severity.HIGH: 1,
                Severity.MEDIUM: 2,
                Severity.LOW: 3,
                Severity.INFO: 4,
            }
            for idx, f in enumerate(sorted(result.findings, key=lambda x: order[x.severity]), 1):
                lines.append(f"### {idx}. [{f.severity.value}] {f.title}\n")
                lines.append(f"**问题描述：** {f.description}\n")
                lines.append(f"**建议措施：** {f.recommendation}\n")
                lines.append(f"**依据：** {f.basis}\n")
        else:
            lines.append("暂未发现明确风险。")
        lines.append("")

        lines.append("## 4. 建议载荷工况\n")
        for x in result.load_cases:
            lines.append(f"- {x}")
        lines.append("")

        lines.append("## 5. FEA / CFD 仿真审查清单\n")
        for x in result.simulation_plan:
            lines.append(f"- {x}")
        lines.append("")

        if result.llm_commentary:
            lines.append("## 6. LLM 专家增强意见\n")
            lines.append(result.llm_commentary.strip())
            lines.append("")

        lines.append("## 7. 下一步建议\n")
        lines.extend([
            "1. 用 JSON 输入补齐几何、材料、外压、内压、厚度、焊缝、边界条件和载荷谱。",
            "2. 先做手算/规范公式包络，再做 FEA/CFD；两者结果差异超过 20% 时必须解释。",
            "3. 对外压壳体和长细杆件做非线性屈曲，加入初始缺陷、偏心和接触间隙。",
            "4. 对面板流载不要只取 qA；需要区分法向压力、切向剪力和局部压力峰值。",
            "5. 输出规范条款矩阵和仿真验证矩阵，用于设计评审会逐项关闭。",
        ])
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _panel_desc(case: EngineeringCase) -> str:
        if case.panel_width_m and case.panel_length_m:
            return f"{case.panel_width_m:.3f} m × {case.panel_length_m:.3f} m，A={case.panel_area_m2:.3f} m²"
        if case.panel_area_m2:
            return f"A={case.panel_area_m2:.3f} m²"
        return "未提供"

    @staticmethod
    def _rod_desc(case: EngineeringCase) -> str:
        parts = []
        if case.rod_diameter_mm:
            parts.append(f"d={case.rod_diameter_mm:.3f} mm")
        if case.member_length_m:
            parts.append(f"L={case.member_length_m:.3f} m")
        if case.axial_load_ton:
            parts.append(f"P={case.axial_load_ton:.3f} tf")
        if case.impact_factor != 1.0:
            parts.append(f"冲击系数={case.impact_factor:.3f}")
        return "，".join(parts) if parts else "未提供"

    @staticmethod
    def _markdown_table(headers: List[str], rows: List[Tuple[Any, ...]]) -> List[str]:
        def clean(x: Any) -> str:
            s = str(x)
            s = s.replace("\n", "<br>")
            return s

        out = []
        out.append("| " + " | ".join(headers) + " |")
        out.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            out.append("| " + " | ".join(clean(x) for x in row) + " |")
        return out


# =============================================================================
# Agent 主体
# =============================================================================


class MarineReviewAgent:
    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None, use_llm: bool = False):
        self.calculator = LoadCalculator()
        self.reviewer = RuleReviewer()
        self.planner = SimulationPlanner()
        self.writer = ReportWriter()
        self.use_llm = use_llm
        self.llm = LLMClient(provider=provider, model=model) if use_llm else None

    def run(self, case: EngineeringCase) -> ReviewResult:
        case.normalize()
        calcs = self.calculator.calculate(case)
        findings = self.reviewer.review(case, calcs)
        load_cases = self.planner.make_load_cases(case)
        sim_plan = self.planner.make_simulation_plan(case)
        result = ReviewResult(
            case=case,
            calculations=calcs,
            findings=findings,
            load_cases=load_cases,
            simulation_plan=sim_plan,
        )
        if self.use_llm and self.llm:
            result.llm_commentary = self.llm.enhance_review(result)
        return result

    def run_to_markdown(self, case: EngineeringCase) -> str:
        return self.writer.to_markdown(self.run(case))


# =============================================================================
# 示例用例
# =============================================================================


def example_case() -> EngineeringCase:
    return EngineeringCase(
        project_name="示例：水下圆柱体侧面面板与压杆稳定性初审",
        equipment_type="underwater_vehicle",
        water_depth_m=300,
        seawater_density_kg_m3=1025,
        speed_kn=20,
        cylinder_diameter_m=8.6,
        cylinder_length_m=20,
        panel_width_m=2,
        panel_length_m=15,
        panel_angle_deg=30,
        internal_pressure_mpa=0.101,
        external_pressure_mpa=None,
        material_yield_mpa=355,
        material_E_gpa=206,
        member_length_m=1.8,
        rod_diameter_mm=90,
        axial_load_ton=20,
        end_condition_k=1.0,
        impact_factor=1.5,
        notes="此示例包含水动力、静水压差、面板载荷和压杆稳定性。",
    ).normalize()


def write_example_json(path: str | Path) -> None:
    case = example_case()
    Path(path).write_text(json.dumps(asdict(case), ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# CLI
# =============================================================================


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="船舶/水下装备工程设计与仿真审查 Agent",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--case", type=str, help="输入 case.json 路径")
    p.add_argument("--text", type=str, help="自然语言工程描述，适合快速初算")
    p.add_argument("--out", type=str, default="marine_review_report.md", help="输出 Markdown 报告路径")
    p.add_argument("--json-out", type=str, default=None, help="可选：输出结构化 JSON 结果路径")
    p.add_argument("--llm", action="store_true", help="启用 LLM 专家增强，需要 openai 包和 API Key")
    p.add_argument("--provider", type=str, default=None, choices=["openai", "deepseek", "compatible", "none"], help="LLM 提供商")
    p.add_argument("--model", type=str, default=None, help="模型名，如 gpt-5.2 / deepseek-v4-flash")
    p.add_argument("--example", action="store_true", help="生成并运行内置示例")
    p.add_argument("--write-example-json", type=str, default=None, help="写出示例 case.json 到指定路径")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_argparser().parse_args(argv)

    if args.write_example_json:
        write_example_json(args.write_example_json)
        print(f"已写出示例 JSON：{args.write_example_json}")
        return 0

    if args.case:
        case = CaseParser.from_json_file(args.case)
    elif args.text:
        case = CaseParser.from_text(args.text)
    elif args.example:
        case = example_case()
    else:
        print("未提供 --case/--text/--example，将进入交互模式。输入工程描述后回车：")
        text = input("> ").strip()
        if not text:
            print("未输入内容，退出。")
            return 1
        case = CaseParser.from_text(text)

    agent = MarineReviewAgent(provider=args.provider, model=args.model, use_llm=args.llm)
    result = agent.run(case)
    md = agent.writer.to_markdown(result)

    out_path = Path(args.out)
    out_path.write_text(md, encoding="utf-8")
    print(f"已生成报告：{out_path.resolve()}")

    if args.json_out:
        # dataclass + Enum JSON 序列化
        def default(o: Any) -> Any:
            if isinstance(o, Enum):
                return o.value
            if dataclasses.is_dataclass(o):
                return asdict(o)
            return str(o)

        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2, default=default), encoding="utf-8")
        print(f"已生成结构化结果：{Path(args.json_out).resolve()}")

    # 控制台打印摘要
    print("\n==== 审查摘要 ====")
    severity_count: Dict[str, int] = {}
    for f in result.findings:
        severity_count[f.severity.value] = severity_count.get(f.severity.value, 0) + 1
    print("风险数量：", ", ".join(f"{k}={v}" for k, v in sorted(severity_count.items())) or "0")
    for f in sorted(result.findings, key=lambda x: [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO].index(x.severity))[:5]:
        print(f"- [{f.severity.value}] {f.title}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
