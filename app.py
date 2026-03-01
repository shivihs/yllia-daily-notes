"""
app.py - Yllia Daily Notes
"""

import logging
from calendar import monthrange
from datetime import date, datetime
from pathlib import Path

import streamlit as st

from modules.database import (
    DB_PATH,
    init_database,
    get_or_create_entry, get_entry, delete_entry, get_entries_in_range,
    add_audio_file, get_audio_files, update_audio_status, delete_audio_file,
    add_transcription, get_transcription, update_transcription,
    get_prompts, get_prompt, add_prompt, update_prompt, delete_prompt,
    increment_prompt_usage,
    add_llm_output, get_llm_outputs, delete_llm_output,
    get_recordings_folder,
)
from modules.transcription import transcribe_audio
from modules.llm import fetch_models, call_llm, DEFAULT_ENDPOINT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

init_database()


# ==================== Page config ====================

st.set_page_config(
    page_title="Yllia Daily Notes",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #1E293B; }
    .stApp { background-color: #0F172A; }
</style>
""", unsafe_allow_html=True)


# ==================== Session state ====================

def _ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default


_ss("label", "_daily_")
_ss("whisper_config", {
    "model_size": "large-v3",
    "language": "pl",
    "device": "cuda",
    "compute_type": "float16",
    "vad_filter": True,
})
_ss("lm_endpoint", DEFAULT_ENDPOINT)
_ss("lm_models", [])
_ss("lm_model", "")
_ss("editing_prompt_id", None)
_ss("last_gen_output", None)
_ss("audio_input_key", 0)


# ==================== Sidebar ====================

def _fmt_date(d: date) -> str:
    return d.strftime("%d.%m.%Y")


with st.sidebar:
    st.markdown("## 📓 Yllia Daily Notes")
    st.caption(f"Dziś: **{_fmt_date(date.today())}**")
    st.divider()

    st.session_state["label"] = st.text_input(
        "Etykieta nagrania",
        value=st.session_state["label"],
        help="Domyślna etykieta nowych nagrań.",
    )

    st.divider()

    with st.expander("🎤 Whisper", expanded=False):
        cfg = st.session_state["whisper_config"]
        cfg["model_size"] = st.selectbox(
            "Model",
            ["large-v3", "medium", "small", "base", "tiny"],
            index=["large-v3", "medium", "small", "base", "tiny"].index(cfg["model_size"]),
        )
        cfg["language"] = st.selectbox(
            "Język",
            ["pl", "en", "de", "fr", "auto"],
            index=["pl", "en", "de", "fr", "auto"].index(cfg["language"]),
        )
        cfg["device"] = st.radio(
            "Urządzenie", ["cuda", "cpu"],
            index=0 if cfg["device"] == "cuda" else 1,
            horizontal=True,
        )
        compute_options = ["float16", "int8", "float32"]
        cfg["compute_type"] = st.selectbox(
            "Typ obliczeń",
            compute_options,
            index=compute_options.index(cfg["compute_type"]),
            help="float16/float32 dla CUDA, int8 dla CPU",
        )
        cfg["vad_filter"] = st.checkbox("VAD Filter", value=cfg["vad_filter"])

    with st.expander("🖥️ LM Studio", expanded=True):
        endpoint_input = st.text_input(
            "Endpoint URL",
            value=st.session_state["lm_endpoint"],
            placeholder="http://127.0.0.1:1234/v1",
        )
        st.session_state["lm_endpoint"] = endpoint_input

        if st.button("🔍 Sprawdź i pobierz modele", use_container_width=True):
            with st.spinner("Łączenie z LM Studio..."):
                models = fetch_models(endpoint_input)
            if models:
                st.session_state["lm_models"] = [m["id"] for m in models]
                if st.session_state["lm_model"] not in st.session_state["lm_models"]:
                    st.session_state["lm_model"] = st.session_state["lm_models"][0]
                st.success(f"Pobrano {len(models)} modeli")
            else:
                st.error("Brak połączenia lub brak modeli")
            st.rerun()

        if st.session_state["lm_models"]:
            models_list = st.session_state["lm_models"]
            current_idx = models_list.index(st.session_state["lm_model"]) if st.session_state["lm_model"] in models_list else 0
            st.session_state["lm_model"] = st.selectbox("Model", models_list, index=current_idx)
        else:
            st.caption("Kliknij 'Sprawdź' aby załadować listę modeli.")

    with st.expander("🗄️ Baza danych", expanded=False):
        if DB_PATH.exists():
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="💾 Utwórz kopię bazy danych",
                data=DB_PATH.read_bytes(),
                file_name=f"journal_{ts}.db",
                mime="application/octet-stream",
                use_container_width=True,
                help="Przeglądarka zaproponuje lokalizację zapisu.",
            )
        else:
            st.caption("Baza danych nie istnieje.")


# ==================== Helper: transkrypcja ====================

def _do_transcribe(file_path: str, audio_id: int) -> bool:
    cfg = st.session_state["whisper_config"]
    result = transcribe_audio(
        file_path,
        model_size=cfg["model_size"],
        language=cfg["language"],
        device=cfg["device"],
        compute_type=cfg["compute_type"],
        vad_filter=cfg["vad_filter"],
    )
    if result and result.get("text"):
        add_transcription(
            audio_id=audio_id,
            text_content=result["text"],
            text_with_timestamps=result.get("text_with_timestamps"),
            model_used=result.get("model_used"),
            language=result.get("language", "pl"),
            processing_time_sec=result.get("processing_time_sec"),
        )
        update_audio_status(audio_id, "transcribed")
        return True
    return False


# ==================== Tabs ====================

tab1, tab2, tab3, tab4 = st.tabs(["🎙️ Nagraj", "⚒️ Opracuj", "📅 Przeglądaj", "💡 Prompty"])


# ──────────────────────────── TAB 1: NAGRAJ ────────────────────────────

with tab1:
    today = date.today()
    entry_id = get_or_create_entry(today)

    col_rec, col_list = st.columns([1, 1], gap="large")

    with col_rec:
        st.markdown(f"### 🎙️ Nagrywanie — {_fmt_date(today)}")

        audio_data = st.audio_input(
            "Nagraj notatkę",
            key=f"audio_rec_{st.session_state['audio_input_key']}",
        )

        note_label = st.text_input(
            "Etykieta",
            value=st.session_state["label"],
            placeholder="_daily_",
            key="rec_label",
        )

        if audio_data:
            c1, c2 = st.columns(2)
            save_only = c1.button("💾 Zapisz", use_container_width=True)
            save_trans = c2.button("💾 + Transkrybuj", use_container_width=True, type="primary")

            if save_only or save_trans:
                ts = datetime.now().strftime("%H%M%S")
                safe_label = note_label.strip().replace(" ", "_") or "_daily_"
                filename = f"{safe_label}_{ts}.wav"
                audio_folder = get_recordings_folder(today)
                file_path = audio_folder / filename
                file_path.write_bytes(audio_data.getvalue())

                audio_id = add_audio_file(
                    entry_id=entry_id,
                    filename=filename,
                    file_path=str(file_path),
                    format="wav",
                    source="recorded",
                    label=safe_label,
                )

                st.session_state["audio_input_key"] += 1

                if save_trans:
                    with st.spinner("Transkrybuję..."):
                        ok = _do_transcribe(str(file_path), audio_id)
                    if ok:
                        st.success("Zapisano i transkrybowano!")
                    else:
                        st.warning("Zapisano, ale transkrypcja nie powiodła się.")
                else:
                    st.success(f"Zapisano: {filename}")

                st.rerun()

    with col_list:
        st.markdown("### 📋 Dzisiejsze nagrania")
        audio_files = get_audio_files(entry_id=entry_id)

        if not audio_files:
            st.caption("Brak nagrań na dziś.")
        else:
            for af in audio_files:
                label_display = af.get("label") or af["filename"]
                icon = "✅" if af["status"] == "transcribed" else "🔴"

                with st.expander(f"{icon} {label_display}", expanded=False):
                    fp = Path(af["file_path"])
                    if fp.exists():
                        st.audio(str(fp))

                    trans = get_transcription(af["id"])

                    if trans:
                        new_txt = st.text_area(
                            "Transkrypcja",
                            value=trans["text_content"],
                            key=f"t_{af['id']}",
                            height=120,
                        )
                        if st.button("💾 Zapisz edycję", key=f"st_{af['id']}"):
                            update_transcription(trans["id"], new_txt)
                            st.success("Zapisano")
                    else:
                        if st.button("📝 Transkrybuj", key=f"tb_{af['id']}"):
                            with st.spinner("Transkrybuję..."):
                                ok = _do_transcribe(af["file_path"], af["id"])
                            if ok:
                                st.success("Gotowe!")
                                st.rerun()
                            else:
                                st.error("Błąd transkrypcji")

                    st.divider()
                    if st.button("🗑️ Usuń nagranie", key=f"da_{af['id']}"):
                        fp.unlink(missing_ok=True)
                        delete_audio_file(af["id"])
                        st.rerun()


# ──────────────────────────── TAB 2: OPRACUJ ────────────────────────────

with tab2:
    st.markdown("### ⚒️ Opracuj notatkę")

    def _on_proc_date_change():
        st.session_state["last_gen_output"] = None

    proc_date = st.date_input(
        "Data", value=date.today(), max_value=date.today(),
        key="proc_date", on_change=_on_proc_date_change,
    )

    entry_proc = get_entry(proc_date)

    if not entry_proc:
        st.info("Brak wpisu dla tej daty. Nagraj najpierw notatkę.")
    else:
        entry_id_p = entry_proc["id"]
        audio_files_p = get_audio_files(entry_id=entry_id_p)

        trans_map = {}
        for af in audio_files_p:
            t = get_transcription(af["id"])
            if t:
                base_key = af.get("label") or af["filename"]
                key = base_key
                counter = 2
                while key in trans_map:
                    key = f"{base_key} ({counter})"
                    counter += 1
                trans_map[key] = (t, af)

        if not trans_map:
            st.warning("Brak transkrypcji. Przejdź do 🎙️ Nagraj i transkrybuj nagrania.")
        else:
            col_mat, col_gen = st.columns([1, 1], gap="large")

            with col_mat:
                st.markdown("#### Materiał")
                mode = st.radio(
                    "Tryb",
                    ["Pojedyncza notatka", "Wszystkie notatki z dnia"],
                    horizontal=True,
                )

                if mode == "Pojedyncza notatka":
                    sel_key = st.selectbox("Wybierz notatkę", list(trans_map.keys()))
                    sel_trans, sel_af = trans_map[sel_key]
                    transcription_text = sel_trans["text_content"]
                    transcription_id = sel_trans["id"]
                    audio_id_for_output = sel_af["id"]
                else:
                    parts = [f"### {lbl}\n{t['text_content']}" for lbl, (t, _) in trans_map.items()]
                    transcription_text = "\n\n---\n\n".join(parts)
                    transcription_id = None
                    audio_id_for_output = None

                with st.expander("Podgląd materiału", expanded=False):
                    st.text_area("", value=transcription_text, height=180, disabled=True,
                                 key=f"mat_{mode[:3]}_{sel_key if mode == 'Pojedyncza notatka' else 'all'}")

            with col_gen:
                st.markdown("#### Generuj opracowanie")

                prompts = get_prompts(active_only=True)
                if not prompts:
                    st.warning("Brak promptów. Dodaj w zakładce 💡 Prompty.")
                else:
                    prompt_map = {p["name"]: p for p in prompts}
                    sel_prompt_name = st.selectbox("Prompt", list(prompt_map.keys()))
                    sel_prompt = prompt_map[sel_prompt_name]

                    with st.expander("Podgląd promptu", expanded=False):
                        st.text_area("", value=sel_prompt["content"], height=180, disabled=True,
                                     key=f"pr_{sel_prompt['id']}")

                    if not st.session_state["lm_model"]:
                        st.warning("Brak wybranego modelu. Ustaw endpoint i pobierz modele w sidebarze.")
                    else:
                        st.caption(f"Model: `{st.session_state['lm_model']}`")

                        col_t, col_tok = st.columns(2)
                        temp = col_t.slider("Temperature", 0.0, 2.0, 0.7, 0.05)
                        max_tok = col_tok.slider("Max tokens", 256, 4096, 1500, 128)

                        if st.button("🚀 Generuj", type="primary", use_container_width=True):
                            if not transcription_text.strip():
                                st.error("Brak materiału do opracowania.")
                            else:
                                final_prompt = sel_prompt["content"].replace("{TRANSCRIPTION}", transcription_text)
                                final_prompt = final_prompt.replace("{ALL_DAY_TRANSCRIPTIONS}", transcription_text)

                                with st.spinner("Generuję..."):
                                    res = call_llm(
                                        endpoint_url=st.session_state["lm_endpoint"],
                                        model_name=st.session_state["lm_model"],
                                        prompt=final_prompt,
                                        temperature=temp,
                                        max_tokens=max_tok,
                                    )
                                if res and res.get("output"):
                                    increment_prompt_usage(sel_prompt["id"])
                                    add_llm_output(
                                        entry_id=entry_id_p,
                                        prompt_id=sel_prompt["id"],
                                        output_content=res["output"],
                                        model_name=st.session_state["lm_model"],
                                        endpoint_url=st.session_state["lm_endpoint"],
                                        audio_id=audio_id_for_output,
                                        transcription_id=transcription_id,
                                        tokens_input=res.get("tokens_input"),
                                        tokens_output=res.get("tokens_output"),
                                        processing_time_sec=res.get("processing_time_sec"),
                                    )
                                    st.session_state["last_gen_output"] = res["output"]
                                    st.rerun()
                                else:
                                    st.error("Błąd generowania. Sprawdź połączenie z LM Studio.")

        if st.session_state.get("last_gen_output"):
            st.divider()
            st.markdown("**Ostatnio wygenerowane:**")
            raw_last = st.toggle("Raw MD", key="raw_last")
            if raw_last:
                st.text_area("", value=st.session_state["last_gen_output"], height=300, disabled=True)
            else:
                st.markdown(st.session_state["last_gen_output"])

        if entry_proc:
            st.divider()
            st.markdown("#### 📋 Opracowania tego dnia")
            outputs = get_llm_outputs(entry_id=entry_id_p)

            if not outputs:
                st.caption("Brak opracowań.")
            else:
                for out in outputs:
                    h = (
                        f"**{out.get('prompt_name', '?')}** · "
                        f"{out.get('model_name', '?')} · "
                        f"{str(out.get('created_at', ''))[:16]}"
                    )
                    with st.expander(h, expanded=False):
                        raw_h = st.toggle("Raw", key=f"raw_{out['id']}")
                        if raw_h:
                            st.text_area("", value=out["output_content"], height=220, disabled=True,
                                         key=f"rc_{out['id']}")
                        else:
                            st.markdown(out["output_content"])

                        if st.button("🗑️ Usuń opracowanie", key=f"do_{out['id']}"):
                            delete_llm_output(out["id"])
                            st.rerun()


# ──────────────────────────── TAB 3: PRZEGLĄDAJ ────────────────────────────

with tab3:
    st.markdown("### 📅 Przeglądaj wpisy")

    MONTHS_PL = [
        "Styczeń", "Luty", "Marzec", "Kwiecień", "Maj", "Czerwiec",
        "Lipiec", "Sierpień", "Wrzesień", "Październik", "Listopad", "Grudzień",
    ]

    now = date.today()
    col_m, col_y, _ = st.columns([2, 2, 4])
    sel_month = col_m.selectbox(
        "Miesiąc", range(1, 13),
        index=now.month - 1,
        format_func=lambda m: MONTHS_PL[m - 1],
    )
    sel_year = col_y.number_input(
        "Rok", min_value=2020, max_value=now.year, value=now.year, step=1
    )

    last_day = monthrange(int(sel_year), sel_month)[1]
    entries_month = get_entries_in_range(
        date(int(sel_year), sel_month, 1),
        date(int(sel_year), sel_month, last_day),
    )

    if not entries_month:
        st.info(f"Brak wpisów w {MONTHS_PL[sel_month - 1]} {sel_year}.")
    else:
        st.caption(f"{len(entries_month)} wpisów")

        for ent in entries_month:
            ent_date = date.fromisoformat(str(ent["entry_date"]))
            afs = get_audio_files(entry_id=ent["id"])
            outs = get_llm_outputs(entry_id=ent["id"])

            hdr = f"**{_fmt_date(ent_date)}**  |  🎙️ {len(afs)}  📝 {len(outs)}"

            with st.expander(hdr, expanded=False):
                if afs:
                    st.markdown("**Nagrania:**")
                    for af in afs:
                        lbl = af.get("label") or af["filename"]
                        ico = "✅" if af["status"] == "transcribed" else "🔴"
                        st.caption(f"{ico} {lbl}")
                        if Path(af["file_path"]).exists():
                            st.audio(af["file_path"])
                        trans = get_transcription(af["id"])
                        if trans:
                            with st.expander("📄 Transkrypcja", expanded=False):
                                st.write(trans["text_content"])

                if outs:
                    st.divider()
                    st.markdown("**Opracowania:**")
                    for out in outs:
                        oh = f"{out.get('prompt_name', '?')} · {out.get('model_name', '?')}"
                        with st.expander(oh, expanded=False):
                            raw_a = st.toggle("Raw", key=f"arc_{out['id']}")
                            if raw_a:
                                st.text_area("", value=out["output_content"], height=200, disabled=True,
                                             key=f"arcc_{out['id']}")
                            else:
                                st.markdown(out["output_content"])

                st.divider()
                if st.button("🗑️ Usuń ten wpis", key=f"del_ent_{ent['id']}"):
                    for af in afs:
                        Path(af["file_path"]).unlink(missing_ok=True)
                    delete_entry(ent_date)
                    st.rerun()


# ──────────────────────────── TAB 4: PROMPTY ────────────────────────────

with tab4:
    st.markdown("### 💡 Prompty")

    col_list, col_ed = st.columns([1, 2], gap="large")

    with col_list:
        st.markdown("#### Lista")
        prompts_all = get_prompts(active_only=False)

        for p in prompts_all:
            is_editing = st.session_state["editing_prompt_id"] == p["id"]
            cp, cd = st.columns([5, 1])
            if cp.button(
                f"{'▶ ' if is_editing else ''}{p['name']}",
                key=f"selp_{p['id']}",
                use_container_width=True,
            ):
                st.session_state["editing_prompt_id"] = p["id"]
                st.rerun()
            if cd.button("🗑", key=f"delp_{p['id']}"):
                delete_prompt(p["id"])
                if st.session_state["editing_prompt_id"] == p["id"]:
                    st.session_state["editing_prompt_id"] = None
                st.rerun()

        st.divider()
        if st.button("➕ Nowy prompt", use_container_width=True):
            st.session_state["editing_prompt_id"] = "new"
            st.rerun()

    with col_ed:
        eid = st.session_state["editing_prompt_id"]

        if eid is None:
            st.info("Wybierz prompt z listy lub utwórz nowy.")

        elif eid == "new":
            st.markdown("#### Nowy prompt")
            with st.form("new_prompt"):
                n_name = st.text_input("Nazwa")
                n_content = st.text_area(
                    "Treść promptu",
                    height=320,
                    placeholder=(
                        "Napisz instrukcję dla modelu...\n\n"
                        "Zmienne: {TRANSCRIPTION} — wybrana notatka  |  "
                        "{ALL_DAY_TRANSCRIPTIONS} — wszystkie notatki dnia"
                    ),
                )
                st.caption("`{TRANSCRIPTION}` — wybrana notatka  |  `{ALL_DAY_TRANSCRIPTIONS}` — wszystkie notatki dnia")
                if st.form_submit_button("💾 Utwórz"):
                    if n_name.strip() and n_content.strip():
                        add_prompt(n_name.strip(), n_content.strip())
                        st.session_state["editing_prompt_id"] = None
                        st.success("Prompt utworzony!")
                        st.rerun()
                    else:
                        st.error("Podaj nazwę i treść.")

        else:
            pd = get_prompt(eid)
            if pd:
                st.markdown(f"#### Edycja: {pd['name']}")
                with st.form("edit_prompt"):
                    e_name = st.text_input("Nazwa", value=pd["name"])
                    e_content = st.text_area("Treść promptu", value=pd["content"], height=320)
                    st.caption("`{TRANSCRIPTION}` — wybrana notatka  |  `{ALL_DAY_TRANSCRIPTIONS}` — wszystkie notatki dnia")
                    if st.form_submit_button("💾 Zapisz"):
                        update_prompt(eid, name=e_name, content=e_content)
                        st.success("Zapisano!")
                        st.rerun()


if __name__ == "__main__":
    pass
