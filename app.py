import os
import math
from typing import Optional
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ==========================================
# 1. СПРАВОЧНИКИ (СанПиН 1.2.3685-21 и корпуса)
# ==========================================
SANPIN_LIMITS = {
    "Централизованное": {
        "ph_min": 6.0, "ph_max": 9.0,
        "fe": 0.3, "mn": 0.1, "pmo": 5.0,
        "hardness": 7.0, "tds": 1000.0,
        "fluoride": 1.5, "strontium": 7.0,
        "turbidity": 1.5, "color": 20.0,
    },
    "Нецентрализованное": {
        "ph_min": 6.0, "ph_max": 9.0,
        "fe": 0.3, "mn": 0.1, "pmo": 7.0,
        "hardness": 10.0, "tds": 1500.0,
        "fluoride": 1.5, "strontium": 7.0,
        "turbidity": 1.5, "color": 30.0,
    },
}

PARAM_META = [
    ("ph", "Водородный показатель (pH)", "ед. pH"),
    ("fe", "Железо общее (Fe)", "мг/л"),
    ("mn", "Марганец (Mn)", "мг/л"),
    ("pmo", "Перманганатная окисляемость (ПМО)", "мгО₂/л"),
    ("hardness", "Жёсткость общая", "°Ж"),
    ("tds", "Общая минерализация (сухой остаток)", "мг/л"),
    ("fluoride", "Фториды (F⁻)", "мг/л"),
    ("strontium", "Стронций (Sr²⁺)", "мг/л"),
    ("turbidity", "Мутность", "мг/л"),
    ("color", "Цветность", "град."),
]

# Стандартные диаметры напорных корпусов (дюймы -> диаметр в метрах)
VESSEL_DIAMETERS = [
    ("1054 (10\")", 0.254), ("1252 (12\")", 0.305), ("1354 (13\")", 0.330),
    ("1465 (14\")", 0.356), ("1665 (16\")", 0.406), ("1865 (18\")", 0.457),
    ("2162 (21\")", 0.533), ("2472 (24\")", 0.610), ("3072 (30\")", 0.762),
    ("3672 (36\")", 0.914), ("4272 (42\")", 1.067), ("4872 (48\")", 1.219),
    ("6386 (63\")", 1.600),
]

# ==========================================
# 2. МОДУЛЬ 1: ПАРСИНГ PDF ЧЕРЕЗ GEMINI
# ==========================================
class WaterAnalysisResult(BaseModel):
    sample_info: Optional[str] = Field(None, description="Объект, место отбора или номер протокола")
    ph: Optional[float] = Field(None, description="pH")
    fe: Optional[float] = Field(None, description="Железо общее, мг/л")
    mn: Optional[float] = Field(None, description="Марганец, мг/л")
    pmo: Optional[float] = Field(None, description="ПМО, мгО2/л")
    hardness: Optional[float] = Field(None, description="Жёсткость общая, °Ж")
    tds: Optional[float] = Field(None, description="Общая минерализация / сухой остаток, мг/л")
    fluoride: Optional[float] = Field(None, description="Фториды (F), мг/л")
    strontium: Optional[float] = Field(None, description="Стронций (Sr), мг/л")
    turbidity: Optional[float] = Field(None, description="Мутность, мг/л")
    color: Optional[float] = Field(None, description="Цветность, град.")
    warnings: list[str] = Field(default_factory=list, description="Примечания по единицам или качеству скана")


def parse_water_pdf(pdf_bytes: bytes, api_key: str) -> WaterAnalysisResult:
    client = genai.Client(api_key=api_key)
    prompt = """
    Ты инженер-технолог по водоподготовке. Извлеки показатели химического анализа воды из PDF-протокола.
    1. Значения '< 0,1', 'менее 0,05', 'не обнаружено' записывай как 0.0.
    2. Если показателя нет в протоколе — оставляй null.
    3. Приведи к стандартным единицам (мг/дм3 = мг/л, ммоль/дм3 для жёсткости = °Ж).
    4. Если указана погрешность ('2,4 ± 0,3') — бери только основное значение (2.4).
    5. Сомнительные цифры или нестандартные единицы (например, ЕМФ) вынеси в warnings.
    """
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"), prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WaterAnalysisResult,
            temperature=0.0,
        ),
    )
    return WaterAnalysisResult.model_validate_json(response.text)


# ==========================================
# 3. МОДУЛЬ 2: РАСЧЁТ ФИЛЬТРОВ И ПОДБОР СХЕМЫ
# ==========================================
def size_filter_group(q_hour: float, v_filt: float, v_wash: float, self_wash: bool) -> dict:
    """Подбирает число и типоразмер корпусов с учётом условия самопромывки (N-1 рабочих моют 1)."""
    s_total_req = q_hour / v_filt
    min_n = 2 if self_wash else 1

    # Минимальное число корпусов, чтобы (N-1) фильтров могли дать расход на промывку одного:
    # (N - 1) * v_filt >= v_wash  =>  N >= (v_wash / v_filt) + 1
    if self_wash:
        n_for_wash = math.ceil(v_wash / v_filt) + 1
        n_vessels = max(min_n, n_for_wash)
    else:
        n_vessels = 1

    # Подбираем минимальный стандартный корпус под требуемую площадь одного фильтра
    s_one_req = s_total_req / n_vessels
    chosen_name, chosen_d = VESSEL_DIAMETERS[-1]
    for name, d in VESSEL_DIAMETERS:
        area = math.pi * (d ** 2) / 4
        if area >= s_one_req:
            chosen_name, chosen_d = name, d
            break

    area_one = math.pi * (chosen_d ** 2) / 4
    q_wash_one = round(area_one * v_wash, 2)
    v_filt_actual = round(q_hour / (n_vessels * area_one), 2)

    return {
        "n": n_vessels,
        "vessel": chosen_name,
        "v_actual": v_filt_actual,
        "q_wash": q_wash_one,
    }


def build_treatment_scheme(water: dict, limits: dict, cfg: dict) -> dict:
    fe = water.get("fe") or 0.0
    mn = water.get("mn") or 0.0
    pmo = water.get("pmo") or 0.0
    hardness = water.get("hardness") or 0.0
    tds = water.get("tds") or 0.0
    fluoride = water.get("fluoride") or 0.0
    strontium = water.get("strontium") or 0.0

    warnings = []
    main_steps = []  # (node_id, label, style_type)
    reagents = []    # (target_node_id, reagent_label)
    bom = []         # (Узел, Позиция, Кол-во, Примечание)

    # --- СЛОЙ 1: ВХОДНАЯ ГИДРАВЛИКА ---
    main_steps.append(("src", f"Исходная вода\\nQ = {cfg['q_hour']} м³/ч, P = {cfg['p_in']} бар", "io"))

    if cfg["p_in"] < 2.5:
        v_tank = round(cfg["q_hour"] * (cfg["tank_min"] / 60.0), 2)
        main_steps.append(("in_tank", f"Приёмная ёмкость\\nV = {v_tank} м³ ({cfg['tank_min']} мин)", "tank"))
        main_steps.append(("ns1", "Насосная станция НС-1", "pump"))
        bom.append(("Входной узел", f"Приёмная ёмкость V ≥ {v_tank} м³", 1, f"Запас на {cfg['tank_min']} мин"))
        bom.append(("Входной узел", "Насосная станция НС-1 (рабочий + резервный)", 1, f"Q = {cfg['q_hour']} м³/ч"))
    elif cfg["p_in"] > 5.0:
        main_steps.append(("reducer", "Редуктор давления", "aux"))
        bom.append(("Входной узел", "Редуктор давления на входе", 1, f"Снижение с {cfg['p_in']} бар"))

    # --- МЕХАНИЧЕСКИЙ ФИЛЬТР ---
    main_steps.append(("mech", f"Механический фильтр\\n({cfg['mech_filter']})", "filter"))
    bom.append(("Мехочистка", f"Фильтр механический ({cfg['mech_filter']})", 1, f"Q = {cfg['q_hour']} м³/ч"))

    # --- СЛОЙ 2: БАЗОВАЯ ОЧИСТКА ---
    has_as_ms = False
    has_carbon = False
    as_ms_info = None
    carbon_info = None
    self_wash = not cfg["opt_wash_ns"]

    if pmo > limits["pmo"]:
        branch = "Ветка 5: Высокая ПМО (Ультрафильтрация + Уголь)"
        main_steps.append(("uf", "Ультрафильтрация (УФ)", "membrane"))
        reagents.append(("uf", "Щёлочь + ГХН + Коагулянт"))
        main_steps.append(("mid_tank", "Промежуточная ёмкость", "tank"))
        main_steps.append(("mid_ns", "Насосная станция", "pump"))

        has_carbon = True
        carbon_info = size_filter_group(cfg["q_hour"], cfg["v_filt"], cfg["v_wash_carbon"], self_wash)
        main_steps.append(("carbon", f"Сорбционные фильтры (Уголь)\\n{carbon_info['n']} шт. × {carbon_info['vessel']}", "filter"))

        bom.append(("Реагенты", "Комплекс дозирования (Щёлочь, ГХН, Коагулянт)", 3, "Перед УФ"))
        bom.append(("Ультрафильтрация", "Установка ультрафильтрации", 1, f"Q = {cfg['q_hour']} м³/ч"))
        bom.append(("Промежуточный узел", "Промежуточная ёмкость + НС", 1, "После УФ"))

    elif (fe > 5.0) or (mn > 0.5):
        branch = "Ветка 2: Высокие Fe/Mn (ГХН + АС/МС + Уголь)"
        if fe > 10.0 or mn > 2.0:
            warnings.append(
                f"Нестандартное превышение (Fe={fe} мг/л, Mn={mn} мг/л)! "
                "Выбрана Ветка 2, требуется ручная проверка технологом."
            )
        has_as_ms = True
        has_carbon = True
        as_ms_info = size_filter_group(cfg["q_hour"], cfg["v_filt"], cfg["v_wash_asms"], self_wash)
        carbon_info = size_filter_group(cfg["q_hour"], cfg["v_filt"], cfg["v_wash_carbon"], self_wash)

        main_steps.append(("asms", f"Фильтры обезжелезивания (АС/МС)\\n{as_ms_info['n']} шт. × {as_ms_info['vessel']}", "filter"))
        reagents.append(("asms", "Щёлочь + ГХН"))
        main_steps.append(("carbon", f"Сорбционные фильтры (Уголь)\\n{carbon_info['n']} шт. × {carbon_info['vessel']}", "filter"))
        bom.append(("Реагенты", "Комплекс дозирования (Щёлочь, ГХН)", 2, "Перед АС/МС"))

    elif (fe > limits["fe"]) or (mn > limits["mn"]):
        branch = "Ветка 1: Небольшие Fe/Mn (Аэрация + АС/МС)"
        has_as_ms = True
        as_ms_info = size_filter_group(cfg["q_hour"], cfg["v_filt"], cfg["v_wash_asms"], self_wash)

        main_steps.append(("aer", "Аэрационная колонна + компрессор", "aux"))
        reagents.append(("aer", "Щёлочь"))
        main_steps.append(("asms", f"Фильтры обезжелезивания (АС/МС)\\n{as_ms_info['n']} шт. × {as_ms_info['vessel']}", "filter"))
        bom.append(("Реагенты", "Комплекс дозирования (Щёлочь)", 1, "Перед аэрацией"))
        bom.append(("Аэрация", "Аэрационный узел в сборе", 1, f"Q = {cfg['q_hour']} м³/ч"))
    else:
        branch = "Базовая очистка от Fe/Mn/ПМО не требуется (в пределах ПДК)"

    # --- ОБВЯЗКА НАПОРНЫХ ФИЛЬТРОВ И САМОПРОМЫВКА ---
    total_pressure_vessels = 0
    filter_groups = 0
    last_filter_id = None

    if has_as_ms:
        n = as_ms_info["n"]
        total_pressure_vessels += n
        filter_groups += 1
        last_filter_id = "asms"
        bom.append(("Фильтры АС/МС", f"Корпус {as_ms_info['vessel']} с загрузкой АС/МС и клапаном", n, f"Vф={as_ms_info['v_actual']} м/ч, Qпром={as_ms_info['q_wash']} м³/ч"))

    if has_carbon:
        n = carbon_info["n"]
        total_pressure_vessels += n
        filter_groups += 1
        last_filter_id = "carbon"
        bom.append(("Фильтры Уголь", f"Корпус {carbon_info['vessel']} с акт. углём и клапаном", n, f"Vф={carbon_info['v_actual']} м/ч, Qпром={carbon_info['q_wash']} м³/ч"))

    if total_pressure_vessels > 0:
        # Индивидуальная обвязка каждого корпуса
        bom.append(("Обвязка фильтров", "Кран отсечной (вход / выход / дренаж)", total_pressure_vessels * 3, "По 3 шт. на каждый корпус"))
        bom.append(("Обвязка фильтров", "Обратный клапан на дренаже", total_pressure_vessels, "По 1 шт. на корпус (защита от подпора)"))
        bom.append(("Дренажный коллектор", "Мембранный клапан регулировки промывки", filter_groups, "По 1 шт. на каждую группу фильтров"))

        if self_wash:
            bom.append(("Самопромывка", "3-ходовой кран с электроприводом", total_pressure_vessels, "Перед клапаном каждого корпуса"))
            bom.append(("Самопромывка", "Байпасный узел подпора (задвижка с э/п + мембр. клапан)", 1, "На коллекторе после последней ступени фильтрации"))
            bom.append(("Самопромывка", "Узел контроля расхода промывки (ротаметр + 3 крана)", 1, "На линии подачи чистой воды на промывку"))
        else:
            bom.append(("Промывка (опция)", "Насосная станция промывки фильтров", 1, "Выбрано инженером вместо самопромывки"))
            bom.append(("Промывка (опция)", "Узел контроля расхода промывки (ротаметр + 3 крана)", 1, "На напорной линии НС промывки"))

    # --- СЛОЙ 3: ДООЧИСТКА (ПОСЛЕ АС/МС и УГЛЯ, ДО ФИНАЛЬНОГО ГХН) ---
    need_ro = (tds > limits["tds"]) or (fluoride > limits["fluoride"]) or (strontium > limits["strontium"])
    need_ix = (hardness > limits["hardness"]) and (not need_ro)

    if need_ro:
        reasons = []
        if tds > limits["tds"]: reasons.append("TDS")
        if fluoride > limits["fluoride"]: reasons.append("F⁻")
        if strontium > limits["strontium"]: reasons.append("Sr²⁺")
        main_steps.append(("ro", f"Обратный осмос\\n(по {', '.join(reasons)})", "membrane"))
        reagents.append(("ro", "Антискалант"))
        bom.append(("Доочистка", "Установка обратного осмоса + дозирование антискаланта", 1, f"Причина: {', '.join(reasons)}"))
    elif need_ix:
        main_steps.append(("ix", f"Ионный обмен (умягчение)\\nРежим: {cfg['ix_mode']}", "filter"))
        bom.append(("Доочистка", f"Установка умягчения ({cfg['ix_mode']}), промывка исходной водой", 1, "Без завязки на самопромывку"))

    # --- ФИНАЛЬНОЕ ОБЕЗЗАРАЖИВАНИЕ (ГХН) ---
    if has_as_ms or has_carbon or pmo > limits["pmo"]:
        main_steps.append(("post_cl", "Финальное обеззараживание (ГХН)", "aux"))
        bom.append(("Обеззараживание", "Комплекс дозирования ГХН (финиш)", 1, "Консервация воды"))

    # --- СЛОЙ 4: ОПЦИИ ИНЖЕНЕРА ---
    if cfg["opt_rchv"]:
        main_steps.append(("rchv", "Резервуар чистой воды (РЧВ)", "tank"))
        bom.append(("Опции", "Резервуар чистой воды (РЧВ)", 1, "Выбрано инженером"))
    if cfg["opt_ns2"]:
        main_steps.append(("ns2", "Насосная станция II подъёма (НС-2)", "pump"))
        bom.append(("Опции", "Насосная станция II подъёма (НС-2)", 1, "Выбрано инженером"))

    main_steps.append(("out", "Потребитель (Очищенная вода)", "io"))

    # --- ГЕНЕРАЦИЯ GRAPHVIZ DOT ---
    rankdir = "TB" if cfg["vertical_chart"] else "LR"
    dot_lines = [
        "digraph G {",
        f'  rankdir="{rankdir}";',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=10, margin="0.15,0.08"];',
        '  edge [fontname="Arial", fontsize=9];',
    ]

    colors = {
        "io": "#E8F5E9",
        "tank": "#E3F2FD",
        "pump": "#FFF3E0",
        "filter": "#E1F5FE",
        "membrane": "#F3E5F5",
        "aux": "#F5F5F5",
    }

    for nid, label, stype in main_steps:
        fill = colors.get(stype, "#FFFFFF")
        dot_lines.append(f'  {nid} [label="{label}", fillcolor="{fill}", color="#455A64"];')

    # Основная линия воды
    for i in range(len(main_steps) - 1):
        dot_lines.append(f'  {main_steps[i][0]} -> {main_steps[i+1][0]} [color="#1565C0", penwidth=2.0];')

    # Узлы реагентов
    for idx, (target, r_label) in enumerate(reagents):
        rid = f"reag_{idx}"
        dot_lines.append(f'  {rid} [label="{r_label}", shape=note, fillcolor="#FFF9C4", color="#F57F17"];')
        dot_lines.append(f'  {rid} -> {target} [color="#F57F17", style=dashed];')

    # Петля самопромывки на блок-схеме
    if total_pressure_vessels > 0 and self_wash and last_filter_id:
        dot_lines.append(
            '  bypass_wash [label="Байпас подпора (э/п задвижка + мембр. кл.)\\n+ Ротаметр (3 крана)", '
            'shape=box, style="dashed,filled", fillcolor="#E0F2F1", color="#00695C"];'
        )
        dot_lines.append(f'  {last_filter_id} -> bypass_wash [color="#00695C", style=dashed, label="чистая на промывку"];')
        if has_as_ms:
            dot_lines.append('  bypass_wash -> asms [color="#00695C", style=dashed];')
        if has_carbon:
            dot_lines.append('  bypass_wash -> carbon [color="#00695C", style=dashed];')

    dot_lines.append("}")
    dot_code = "\n".join(dot_lines)

    return {
        "branch": branch,
        "warnings": warnings,
        "bom": bom,
        "dot": dot_code,
    }


# ==========================================
# 4. ИНТЕРФЕЙС STREAMLIT
# ==========================================
st.set_page_config(page_title="Водоподготовка: Анализ и Блок-схема", layout="wide")
st.title("Подбор схемы водоподготовки (Модули 1 + 2)")

with st.sidebar:
    st.header("1. API и Нормативы")
    api_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
    water_type = st.radio("СанПиН 1.2.3685-21", ["Централизованное", "Нецентрализованное"])

    st.header("2. Гидравлика и Мехочистка")
    q_hour = st.number_input("Расход часовой, м³/ч", min_value=0.1, value=5.0, step=0.5)
    q_day = st.number_input("Расход суточный, м³/сут", min_value=0.5, value=50.0, step=5.0)
    p_in = st.number_input("Давление на входе, бар", min_value=0.0, max_value=16.0, value=3.0, step=0.5)
    tank_min = st.number_input("Запас приёмной ёмкости, мин", min_value=5, max_value=120, value=10, step=5)
    mech_filter = st.selectbox(
        "Механический фильтр на входе",
        ["Дисковый с автопромывкой", "Мешочный «Центропюр»", "Сканерный с автопромывкой"],
        index=0,
    )

    st.header("3. Фильтры и Опции")
    v_filt = st.number_input("Скорость фильтрации, м/ч", min_value=3.0, max_value=15.0, value=7.5, step=0.5)
    v_wash_asms = st.number_input("Скорость промывки АС/МС, м/ч", min_value=10.0, max_value=40.0, value=25.0, step=1.0)
    v_wash_carbon = st.number_input("Скорость промывки Угля, м/ч", min_value=10.0, max_value=35.0, value=20.0, step=1.0)
    ix_mode = st.selectbox("Схема ионного обмена", ["Twin (по умолчанию)", "Single", "Duplex / Каскад"])

    opt_rchv = st.checkbox("Добавить РЧВ")
    opt_ns2 = st.checkbox("Добавить НС-2")
    opt_wash_ns = st.checkbox("Отдельная НС промывки (вместо самопромывки)")
    vertical_chart = st.checkbox("Вертикальная блок-схема (удобно для телефона)", value=True)

# Инициализация состояния
if "parsed_data" not in st.session_state:
    st.session_state["parsed_data"] = {key: None for key, _, _ in PARAM_META}
    st.session_state["parsed_data"]["warnings"] = []
    st.session_state["parsed_data"]["sample_info"] = ""

tab1, tab2 = st.tabs(["1. Анализ воды (PDF / Ввод)", "2. Технологическая схема и Обвязка"])

# --- ВКЛАДКА 1: АНАЛИЗ ВОДЫ ---
with tab1:
    uploaded_file = st.file_uploader("Загрузите протокол анализа воды (PDF)", type=["pdf"])
    if uploaded_file and st.button("Распознать протокол", type="primary"):
        if not api_key:
            st.error("Укажите Gemini API Key в боковом меню (стрелка > сверху слева).")
        else:
            with st.spinner("Читаю PDF через Gemini..."):
                try:
                    parsed = parse_water_pdf(uploaded_file.read(), api_key)
                    st.session_state["parsed_data"] = parsed.model_dump()
                    st.success("Готово! Проверьте цифры ниже и перейдите на вкладку 2.")
                except Exception as e:
                    st.error(f"Ошибка распознавания: {e}")

    data = st.session_state["parsed_data"]
    limits = SANPIN_LIMITS[water_type]

    if data.get("sample_info"):
        st.info(f"**Протокол:** {data['sample_info']}")
    for w in data.get("warnings", []):
        st.warning(f"Примечание ИИ: {w}")

    rows = []
    for key, label, unit in PARAM_META:
        pdk_str = f"{limits['ph_min']}–{limits['ph_max']}" if key == "ph" else str(limits[key])
        rows.append({"Код": key, "Показатель": label, "Ед. изм.": unit, "Факт": data.get(key), "ПДК": pdk_str})
    df = pd.DataFrame(rows)

    st.subheader("Состав воды (можно править или вбить вручную)")
    edited_df = st.data_editor(
        df[["Показатель", "Ед. изм.", "Факт", "ПДК"]],
        column_config={
            "Показатель": st.column_config.TextColumn(disabled=True),
            "Ед. изм.": st.column_config.TextColumn(disabled=True),
            "Факт": st.column_config.NumberColumn(format="%.3f"),
            "ПДК": st.column_config.TextColumn(disabled=True),
        },
        use_container_width=True,
        hide_index=True,
    )

    # Собираем проверенные значения для Модуля 2
    verified_water = {}
    exceedances = []
    for idx, row in edited_df.iterrows():
        code = df.loc[idx, "Код"]
        val = row["Факт"]
        if pd.isna(val):
            verified_water[code] = None
            continue
        verified_water[code] = float(val)
        if code == "ph":
            if val < limits["ph_min"] or val > limits["ph_max"]:
                exceedances.append((row["Показатель"], val, row["ПДК"], "Вне диапазона"))
        elif val > limits[code]:
            exceedances.append((row["Показатель"], val, row["ПДК"], f"в {round(val / limits[code], 2)} раз"))

    if exceedances:
        st.subheader("Превышения ПДК")
        st.dataframe(pd.DataFrame(exceedances, columns=["Показатель", "Факт", "ПДК", "Превышение"]), use_container_width=True, hide_index=True)
    else:
        st.success("Превышений ПДК по введённым данным нет.")

# --- ВКЛАДКА 2: ТЕХНОЛОГИЧЕСКАЯ СХЕМА ---
with tab2:
    cfg = {
        "q_hour": q_hour, "q_day": q_day, "p_in": p_in, "tank_min": tank_min,
        "mech_filter": mech_filter, "v_filt": v_filt,
        "v_wash_asms": v_wash_asms, "v_wash_carbon": v_wash_carbon,
        "ix_mode": ix_mode, "opt_rchv": opt_rchv, "opt_ns2": opt_ns2,
        "opt_wash_ns": opt_wash_ns, "vertical_chart": vertical_chart,
    }
    res = build_treatment_scheme(verified_water, limits, cfg)

    st.success(f"**Выбранная технология:** {res['branch']}")
    for w in res["warnings"]:
        st.error(w)

    st.subheader("Блок-схема очистки")
    st.graphviz_chart(res["dot"], use_container_width=True)

    st.subheader("Предварительная спецификация оборудования и обвязки")
    bom_df = pd.DataFrame(res["bom"], columns=["Узел", "Позиция", "Кол-во", "Примечание"])
    st.dataframe(bom_df, use_container_width=True, hide_index=True)
