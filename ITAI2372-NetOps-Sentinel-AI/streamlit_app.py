"""Interactive Streamlit NOC Dashboard for NetOps Sentinel AI (ITAI-2372 Capstone)."""
import streamlit as st
from netops_sentinel import NetOpsSentinelOrchestrator

st.set_page_config(page_title="NetOps Sentinel AI — Campus NOC Copilot", layout="wide")
st.title("NetOps Sentinel AI — Multi-Agent Network Incident Triage & RAG")
st.caption("ITAI-2372 Final Project Showcase | Denis Aosa (denisbosire97-ai) | Houston Community College")


@st.cache_resource
def load_orchestrator():
    return NetOpsSentinelOrchestrator()


sentinel = load_orchestrator()

col1, col2 = st.columns([1.2, 1])
with col1:
    device = st.selectbox("Source Network Node (3100 Main / Campus MDF-IDF):", list(sentinel.agent3_topo.graph.nodes()))
    syslog = st.text_area(
        "Incoming Syslog / SNMP Trap Message:",
        "SFP-DOM-3-RX_LOW: TenGigabitEthernet1/1/1 optical rx power low fault CRC input errors rising on core uplink",
        height=100,
    )
with col2:
    rx_dbm = st.slider("Optical Rx Power (dBm)", -30.0, 0.0, -23.4, 0.1)
    pkt_loss = st.slider("ICMP Packet Loss (%)", 0.0, 100.0, 39.0, 0.5)
    lat_ms = st.slider("Round-Trip Latency (ms)", 0.5, 200.0, 52.0, 0.5)
    crc_err = st.number_input("Interface CRC Error Count", 0, 5000, 385)
    ups_pct = st.slider("MDF/IDF UPS Battery Charge (%)", 5.0, 100.0, 99.0, 0.5)

if st.button("Run 4-Agent Triage Pipeline", type="primary"):
    report = sentinel.triage_incident({
        "device": device,
        "syslog": syslog,
        "optical_rx_dbm": rx_dbm,
        "packet_loss_pct": pkt_loss,
        "latency_ms": lat_ms,
        "crc_errors": crc_err,
        "ups_battery_pct": ups_pct,
    })
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("SLA Severity", report["severity"], f"{report['sla_target_minutes']} min SLA")
    m2.metric("Fault Domain", report["fault_domain"], f"{report['confidence']:.1%} conf")
    m3.metric("Triage Latency", f"{report['triage_latency_ms']} ms", "vs 18 min manual")
    m4.metric("Human Gate", report["human_in_the_loop_gate"])
    st.subheader("Blast Radius & Retrieved RAG Runbook")
    st.info(f"**Scope:** {report['impacted_scope']}\n\n**Runbook:** {report['primary_runbook']}\n\n**Action Plan:** {report['recommended_cli_and_field_steps']}")
