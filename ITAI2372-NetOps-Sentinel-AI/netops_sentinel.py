"""
NetOps Sentinel AI — Multi-Agent Network Incident Triage & RAG Runbook Platform
Author: Denis Aosa (denisbosire97-ai) | ITAI-2372 Final Project Showcase (Fall 2026)
"""
import time
import unittest
from dataclasses import dataclass
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity


RUNBOOK_KB = [
    {
        "id": "SOP-L1-01",
        "domain": "L1_Fiber_Optics",
        "title": "Single-Mode / Multi-Mode SFP+ Optical Rx Power Degradation & CRC Faults",
        "symptoms": "SFP DOM optical receive power below -18 dBm, rising input CRC errors, link flapping on core/distribution fiber uplinks.",
        "actions": "1) Run 'show interfaces transceiver detail' to verify Rx/Tx dBm. 2) Inspect & clean LC/SC fiber patch ferrules at MDF/IDF patch panel. 3) Test span with OTDR/VFL and swap spare SFP+ optic if attenuation persists."
    },
    {
        "id": "SOP-L1-02",
        "domain": "L1_Fiber_Optics",
        "title": "Cat6A Copper Patch / PoE Surveillance Camera Physical Link Down",
        "symptoms": "PoE endpoint unreachable, line protocol down, TDR cable fault or damaged RJ45 termination in IDF closet.",
        "actions": "1) Run 'test cable-diagnostics tdr interface' on access switch. 2) Re-terminate Cat6A jack, verify patch panel port mapping, and confirm PoE+ wattage budget ('show power inline')."
    },
    {
        "id": "SOP-UPS-01",
        "domain": "L1_Power_UPS",
        "title": "MDF / IDF Closet UPS Utility Power Loss & Battery Runtime Critical",
        "symptoms": "SNMP trap UPS on battery, input AC voltage 0V, battery capacity <35% or internal battery temperature elevated.",
        "actions": "1) Verify building breaker & PDU feed for affected MDF/IDF rack. 2) Shed non-critical PoE loads if runtime <15 min. 3) Schedule hot-swappable sealed lead-acid battery cartridge replacement and log maintenance ticket."
    },
    {
        "id": "SOP-UPS-02",
        "domain": "L1_Power_UPS",
        "title": "UPS Battery End-of-Life Self-Test Failure & Replace-Battery Alarm",
        "symptoms": "Periodic UPS self-test failed, high internal resistance, voltage sag under rack load.",
        "actions": "1) Inspect battery installation date in MDF asset log. 2) Pre-stage replacement RBC battery pack during Sunday maintenance window while keeping dual-PSU core switches on redundant A/B feeds."
    },
    {
        "id": "SOP-L2-01",
        "domain": "L2_Switching_VLAN",
        "title": "Spanning Tree (STP) Topology Change Storm & MAC Flapping",
        "symptoms": "MAC address flapping between two trunk ports, rapid STP TCN notifications, high switch CPU and broadcast storm.",
        "actions": "1) Run 'show spanning-tree detail' and 'show mac address-table notification'. 2) Enable BPDU Guard / Loop Guard on edge ports and shut down unauthorized looped patch cord in IDF closet."
    },
    {
        "id": "SOP-L2-02",
        "domain": "L2_Switching_VLAN",
        "title": "802.1Q Trunk Native VLAN Mismatch & Access Port VLAN Misconfiguration",
        "symptoms": "CDP/LLDP native VLAN mismatch syslog, subnet endpoints isolated after EOL switch migration.",
        "actions": "1) Compare 'show interfaces trunk' allowed/native VLANs on both ends of uplink. 2) Align native VLAN ID and update post-migration port-mapping documentation."
    },
    {
        "id": "SOP-L3-01",
        "domain": "L3_Routing_IP",
        "title": "OSPF Neighbor Adjacency Drop / MTU Mismatch on Core-Distribution SVI",
        "symptoms": "OSPF neighbor state DOWN or EXSTART/EXCHANGE stuck, dead timer expired, high inter-VLAN ICMP packet loss.",
        "actions": "1) Run 'show ip ospf neighbor' and 'ping <peer> size 1500 df-bit'. 2) Match interface IP MTU, hello/dead timers, and area authentication keys across core & distribution routers."
    },
    {
        "id": "SOP-L3-02",
        "domain": "L3_Routing_IP",
        "title": "IP Helper / DHCP Relay Exhaustion & Duplicate Gateway IP Conflict",
        "symptoms": "Clients failing to obtain DHCP leases across routed VLANs, ARP conflict on default gateway SVI, elevated ICMP latency.",
        "actions": "1) Verify 'ip helper-address' points to active Infoblox/Windows DHCP server. 2) Check DHCP scope utilization and clear stale ARP entries ('show ip arp')."
    },
    {
        "id": "SOP-SEC-01",
        "domain": "Security_Rogue_DHCP",
        "title": "Rogue DHCP Server / DHCP Snooping Violation on Campus Access Port",
        "symptoms": "DHCP_SNOOPING-5-DHCP_SNOOPING_UNTRUSTED_PORT syslog, unauthorized router handing out 192.168.x.x leases.",
        "actions": "1) Immediately place offending IDF switchport in err-disable / shutdown. 2) Verify 'ip dhcp snooping trust' exists ONLY on upstream distribution trunks and trace physical wall jack."
    },
    {
        "id": "SOP-SEC-02",
        "domain": "Security_Rogue_DHCP",
        "title": "Port-Security sticky MAC Violation & ARP Spoofing Alert",
        "symptoms": "PM-4-ERR_DISABLE psecure-violation, Dynamic ARP Inspection (DAI) dropping invalid ARP replies.",
        "actions": "1) Inspect offending MAC via 'show port-security address'. 2) Confirm authorized device move with campus IT desk before issuing 'shut / no shut' recovery."
    },
    {
        "id": "SOP-NRM-01",
        "domain": "Normal_Heartbeat",
        "title": "Routine Scheduled Telemetry Heartbeat & NTP Synchronization OK",
        "symptoms": "Nominal optical Rx (-4 to -9 dBm), 0% ICMP loss, <3 ms latency, UPS online 100% charge.",
        "actions": "No remediation required. Archive baseline telemetry snapshot for SLA compliance trend reporting."
    }
]


def build_campus_topology() -> nx.DiGraph:
    """Models a realistic campus Core (3100 Main) -> Distribution MDF -> Access IDF -> Endpoint hierarchy."""
    g = nx.DiGraph()
    nodes = [
        ("Core-3100Main-SW01", {"tier": "Core", "users": 2400}),
        ("MDF-BldgA-Dist01", {"tier": "MDF_Dist", "users": 850}),
        ("MDF-BldgB-Dist02", {"tier": "MDF_Dist", "users": 720}),
        ("MDF-DataCtr-UPS01", {"tier": "Power_MDF", "users": 1200}),
        ("IDF-Floor2-SW01", {"tier": "IDF_Access", "users": 240}),
        ("IDF-Floor3-SW02", {"tier": "IDF_Access", "users": 210}),
        ("IDF-Lab4-PoE03", {"tier": "IDF_Access", "users": 180}),
        ("IDF-ClosetB-UPS02", {"tier": "Power_IDF", "users": 210}),
        ("VLAN40-IPCam-Cluster", {"tier": "Endpoints", "users": 65}),
        ("VLAN20-AI-ComputeLab", {"tier": "Endpoints", "users": 120}),
        ("VLAN10-AdminVoIP", {"tier": "Endpoints", "users": 190}),
    ]
    g.add_nodes_from(nodes)
    edges = [
        ("MDF-DataCtr-UPS01", "Core-3100Main-SW01"),
        ("Core-3100Main-SW01", "MDF-BldgA-Dist01"),
        ("Core-3100Main-SW01", "MDF-BldgB-Dist02"),
        ("MDF-BldgA-Dist01", "IDF-Floor2-SW01"),
        ("MDF-BldgA-Dist01", "IDF-Floor3-SW02"),
        ("MDF-BldgB-Dist02", "IDF-Lab4-PoE03"),
        ("IDF-ClosetB-UPS02", "IDF-Floor3-SW02"),
        ("IDF-Floor2-SW01", "VLAN10-AdminVoIP"),
        ("IDF-Floor3-SW02", "VLAN40-IPCam-Cluster"),
        ("IDF-Lab4-PoE03", "VLAN20-AI-ComputeLab"),
    ]
    g.add_edges_from(edges)
    return g


def generate_telemetry_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generates a balanced, realistic 1,500-event network syslog & sensor telemetry dataset."""
    rng = np.random.RandomState(seed)
    per_class = n_samples // 6
    templates = {
        "L1_Fiber_Optics": [
            "SFP-DOM-3-RX_LOW: TenGigabitEthernet1/1/1 optical rx power low fault crc input errors rising",
            "LINK-3-UPDOWN: Fiber uplink flap detected high attenuation dirty LC connector or failing SFP transceiver",
            "ETH-4-CRC_THRESHOLD: Physical layer FCS/CRC frame errors on MDF-IDF trunk cable diagnostic fault",
            "POE-3-LINK_DOWN: IP surveillance camera port Gi1/0/24 physical link loss TDR open pair detected"
        ],
        "L1_Power_UPS": [
            "UPS-2-ON_BATTERY: Utility AC power lost in MDF closet running on UPS battery runtime remaining low",
            "UPS-3-REPLACE_BATTERY: Scheduled UPS self-test failed high internal battery resistance RBC replacement needed",
            "POWER-2-VOLTAGE_SAG: PDU input voltage drop detected IDF rack transferred to backup battery inverter",
            "UPS-1-LOW_RUNTIME: Critical battery capacity below 25 percent elevated closet temperature alert"
        ],
        "L2_Switching_VLAN": [
            "SW_MATM-4-MACFLAP_NOTIF: Host MAC flapping between trunk Gi1/0/1 and Gi1/0/14 spanning-tree loop suspected",
            "CDP-4-NATIVE_VLAN_MISMATCH: Native VLAN mismatch discovered on 802.1Q trunk after switch migration",
            "SPANTREE-2-TCN_STORM: Excessive STP topology change notifications high broadcast utilization on VLAN 20",
            "VLAN-3-TRUNK_PRUNED: Access VLAN missing from allowed trunk list isolating classroom floor endpoints"
        ],
        "L3_Routing_IP": [
            "OSPF-5-ADJCHG: Process 10 neighbor 10.20.0.1 on Vlan100 from FULL to DOWN dead timer expired",
            "OSPF-4-MTU_MISMATCH: Neighbor stuck in EXSTART state interface MTU mismatch across core SVI link",
            "DHCP-3-RELAY_TIMEOUT: IP helper-address timeout no DHCPOFFER received across routed campus subnet",
            "IP-4-DUPADDR: Duplicate IP address detected on default gateway SVI ARP table instability"
        ],
        "Security_Rogue_DHCP": [
            "DHCP_SNOOPING-5-UNTRUSTED_PORT: Unauthorized DHCPOFFER packet dropped on untrusted access port Gi2/0/19",
            "PM-4-ERR_DISABLE: psecure-violation error detected sticky MAC limit exceeded on public jack",
            "DAI-4-INVALID_ARP: Dynamic ARP Inspection dropped spoofed ARP reply on untrusted edge port",
            "ROGUE-2-ROUTER_ALERT: Unknown consumer router broadcasting rogue 192.168.0.1 DHCP leases on campus VLAN"
        ],
        "Normal_Heartbeat": [
            "SYS-6-HEARTBEAT: Interface status nominal NTP synchronized 0 packet loss normal rack thermals",
            "SNMP-6-POLL_OK: Routine 5-minute health poll normal optical levels and UPS online 100 percent",
            "NETFLOW-6-SUMMARY: Standard campus traffic baseline within SLA latency and bandwidth thresholds",
            "CONFIG-6-AUDIT_OK: Nightly configuration backup completed zero drift detected on distribution switch"
        ]
    }
    devices_by_class = {
        "L1_Fiber_Optics": ["Core-3100Main-SW01", "MDF-BldgA-Dist01", "IDF-Floor3-SW02"],
        "L1_Power_UPS": ["MDF-DataCtr-UPS01", "IDF-ClosetB-UPS02"],
        "L2_Switching_VLAN": ["MDF-BldgB-Dist02", "IDF-Floor2-SW01", "IDF-Lab4-PoE03"],
        "L3_Routing_IP": ["Core-3100Main-SW01", "MDF-BldgA-Dist01", "MDF-BldgB-Dist02"],
        "Security_Rogue_DHCP": ["IDF-Floor2-SW01", "IDF-Lab4-PoE03"],
        "Normal_Heartbeat": ["Core-3100Main-SW01", "MDF-BldgA-Dist01", "IDF-Floor2-SW01", "IDF-Lab4-PoE03"]
    }
    noise_words = ["urgent", "campus", " closet", "check", "port", "alert", "monitor", "main", "log", "status"]
    rows = []
    for cls, msgs in templates.items():
        for _ in range(per_class):
            base_msg = msgs[rng.randint(0, len(msgs))]
            # Add realistic token dropout/jitter so text+sensor fusion is genuinely tested
            words = base_msg.split()
            if rng.rand() < 0.25 and len(words) > 6:
                words.pop(rng.randint(1, len(words) - 1))
            msg = " ".join(words) + " " + noise_words[rng.randint(0, len(noise_words))]
            dev = devices_by_class[cls][rng.randint(0, len(devices_by_class[cls]))]

            if cls == "L1_Fiber_Optics":
                rx_dbm = rng.normal(-22.5, 3.0)
                pkt_loss = rng.uniform(8, 48)
                lat_ms = rng.normal(42, 14)
                crc_err = int(max(15, rng.normal(320, 120)))
                ups_pct = rng.normal(99, 1.0)
            elif cls == "L1_Power_UPS":
                rx_dbm = rng.normal(-6.8, 1.5)
                pkt_loss = rng.uniform(0, 12)
                lat_ms = rng.normal(9, 4)
                crc_err = int(max(0, rng.normal(2, 2)))
                ups_pct = rng.uniform(12, 58)
            elif cls == "L2_Switching_VLAN":
                rx_dbm = rng.normal(-7.2, 1.6)
                pkt_loss = rng.uniform(10, 55)
                lat_ms = rng.normal(68, 20)
                crc_err = int(max(0, rng.normal(14, 8)))
                ups_pct = rng.normal(99, 1.0)
            elif cls == "L3_Routing_IP":
                rx_dbm = rng.normal(-7.0, 1.5)
                pkt_loss = rng.uniform(15, 65)
                lat_ms = rng.normal(95, 25)
                crc_err = int(max(0, rng.normal(4, 3)))
                ups_pct = rng.normal(99, 1.0)
            elif cls == "Security_Rogue_DHCP":
                rx_dbm = rng.normal(-6.9, 1.4)
                pkt_loss = rng.uniform(1, 14)
                lat_ms = rng.normal(18, 7)
                crc_err = int(max(0, rng.normal(1, 2)))
                ups_pct = rng.normal(99, 1.0)
            else:
                rx_dbm = rng.normal(-6.2, 1.1)
                pkt_loss = rng.uniform(0, 0.8)
                lat_ms = rng.normal(2.4, 0.9)
                crc_err = 0
                ups_pct = rng.normal(99.5, 0.4)

            rows.append({
                "device": dev,
                "syslog": msg,
                "optical_rx_dbm": round(float(rx_dbm), 2),
                "packet_loss_pct": round(float(max(0.0, pkt_loss)), 2),
                "latency_ms": round(float(max(0.5, lat_ms)), 2),
                "crc_errors": int(crc_err),
                "ups_battery_pct": round(float(min(100.0, max(5.0, ups_pct))), 1),
                "fault_class": cls
            })
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "event_id", [f"EVT-{1000 + i}" for i in range(len(df))])
    return df


class TelemetryClassifierAgent:
    """Agent 1: Hybrid NLP Syslog + Numeric Telemetry Fault-Domain Classifier."""
    NUM_COLS = ["optical_rx_dbm", "packet_loss_pct", "latency_ms", "crc_errors", "ups_battery_pct"]

    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=800, ngram_range=(1, 2), stop_words="english")
        self.scaler = StandardScaler()
        self.models = {
            "RandomForest": RandomForestClassifier(n_estimators=180, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
            "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
        }
        self.best_model = self.models["RandomForest"]

    def _featurize(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        x_txt = self.tfidf.fit_transform(df["syslog"]).toarray() if fit else self.tfidf.transform(df["syslog"]).toarray()
        x_num = self.scaler.fit_transform(df[self.NUM_COLS]) if fit else self.scaler.transform(df[self.NUM_COLS])
        return np.hstack([x_txt, x_num])

    def fit_benchmark(self, df: pd.DataFrame) -> pd.DataFrame:
        tr_idx, te_idx = train_test_split(df.index, test_size=0.2, stratify=df["fault_class"], random_state=42)
        X_tr = self._featurize(df.loc[tr_idx], fit=True)
        X_te = self._featurize(df.loc[te_idx], fit=False)
        y_tr, y_te = df.loc[tr_idx, "fault_class"].values, df.loc[te_idx, "fault_class"].values
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        bench = []
        for name, mdl in self.models.items():
            mdl.fit(X_tr, y_tr)
            preds = mdl.predict(X_te)
            acc = accuracy_score(y_te, preds)
            p, r, f1, _ = precision_recall_fscore_support(y_te, preds, average="macro")
            cv_sc = cross_val_score(mdl, X_tr, y_tr, cv=cv, scoring="accuracy")
            bench.append({"Model": name, "Test_Acc": acc, "Macro_F1": f1, "CV_Mean": cv_sc.mean(), "CV_Std": cv_sc.std()})

        self.best_model = self.models["RandomForest"]
        self.classes_ = self.best_model.classes_
        self.cm_ = confusion_matrix(y_te, self.best_model.predict(X_te), labels=self.classes_)
        return pd.DataFrame(bench)

    def predict_event(self, event_row: dict) -> dict:
        one_df = pd.DataFrame([event_row])
        x = self._featurize(one_df, fit=False)
        probs = self.best_model.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        return {
            "predicted_class": str(self.classes_[idx]),
            "confidence": round(float(probs[idx]), 4),
            "requires_human_approval": bool(probs[idx] < 0.75 or self.classes_[idx] != "Normal_Heartbeat")
        }


class RAGRunbookAgent:
    """Agent 2: Dense Semantic Vector RAG Retriever over Authoritative NOC Runbooks."""

    def __init__(self, kb=None):
        self.kb = kb or RUNBOOK_KB
        self.corpus = [f"{r['domain']} {r['title']}. {r['symptoms']} {r['actions']}" for r in self.kb]
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
            self.embs = self.encoder.encode(self.corpus, normalize_embeddings=True, show_progress_bar=False)
            self.backend = "SentenceTransformer(all-MiniLM-L6-v2, 384-d)"
        except Exception:
            self.vec = TfidfVectorizer(stop_words="english")
            self.embs = self.vec.fit_transform(self.corpus).toarray()
            self.encoder = None
            self.backend = "TFIDF-CosineFallback"

    def retrieve(self, query_text: str, predicted_domain: str = None, top_k: int = 2) -> list:
        q = f"{predicted_domain or ''} {query_text}".strip()
        q_vec = self.encoder.encode([q], normalize_embeddings=True) if self.encoder is not None else self.vec.transform([q]).toarray()
        sims = cosine_similarity(q_vec, self.embs)[0]
        order = np.argsort(sims)[::-1][:top_k]
        return [{**self.kb[i], "similarity": round(float(sims[i]), 4)} for i in order]


class TopologyBlastRadiusAgent:
    """Agent 3: NetworkX Campus Dependency Graph Blast-Radius & Impact Calculator."""

    def __init__(self, graph: nx.DiGraph = None):
        self.graph = graph or build_campus_topology()

    def assess_impact(self, device: str) -> dict:
        if device not in self.graph:
            return {"device": device, "tier": "Edge", "downstream_devices": [], "impacted_users": 25}
        descendants = list(nx.descendants(self.graph, device))
        users = self.graph.nodes[device].get("users", 50) + sum(self.graph.nodes[d].get("users", 0) for d in descendants)
        return {
            "device": device,
            "tier": self.graph.nodes[device].get("tier", "Access"),
            "downstream_devices": descendants,
            "impacted_users": int(users)
        }


class SLADecisionAgent:
    """Agent 4: Multi-Factor SLA Severity & Incident Dispatch Brief Generator."""

    @staticmethod
    def decide(event: dict, clf_out: dict, rag_hits: list, impact: dict) -> dict:
        cls = clf_out["predicted_class"]
        if cls == "Normal_Heartbeat":
            sev, sla_min, window = "P4-Informational", 1440, "None (Auto-Archived)"
        elif impact["tier"] in {"Core", "Power_MDF"} or event["ups_battery_pct"] < 30 or event["packet_loss_pct"] > 35:
            sev, sla_min, window = "P1-Critical", 15, "Immediate Emergency Dispatch (24x7 On-Call)"
        elif cls in {"Security_Rogue_DHCP", "L3_Routing_IP", "L1_Fiber_Optics"}:
            sev, sla_min, window = "P2-High", 30, "Immediate Field Isolation + Sunday EOL Follow-Up"
        else:
            sev, sla_min, window = "P3-Moderate", 120, "Next Scheduled Off-Hours Maintenance Window"

        top_sop = rag_hits[0]
        return {
            "severity": sev,
            "sla_target_minutes": sla_min,
            "dispatch_window": window,
            "fault_domain": cls,
            "confidence": clf_out["confidence"],
            "human_in_the_loop_gate": "REQUIRED BEFORE CLI WRITE" if sev in {"P1-Critical", "P2-High"} else "READ-ONLY AUTO",
            "impacted_scope": f"{impact['device']} ({impact['tier']}) -> {len(impact['downstream_devices'])} downstream nodes (~{impact['impacted_users']} users)",
            "primary_runbook": f"{top_sop['id']}: {top_sop['title']} (sim={top_sop['similarity']})",
            "recommended_cli_and_field_steps": top_sop["actions"]
        }


class NetOpsSentinelOrchestrator:
    """Unified 4-Agent Orchestrator for Campus Data Center Incident Triage."""

    def __init__(self):
        self.df = generate_telemetry_dataset(1500, seed=42)
        self.agent1_clf = TelemetryClassifierAgent()
        self.bench_df = self.agent1_clf.fit_benchmark(self.df)
        self.agent2_rag = RAGRunbookAgent()
        self.agent3_topo = TopologyBlastRadiusAgent()
        self.agent4_sla = SLADecisionAgent()

    def triage_incident(self, event: dict) -> dict:
        t0 = time.perf_counter()
        clf_out = self.agent1_clf.predict_event(event)
        rag_hits = self.agent2_rag.retrieve(event["syslog"], predicted_domain=clf_out["predicted_class"], top_k=2)
        impact = self.agent3_topo.assess_impact(event["device"])
        decision = self.agent4_sla.decide(event, clf_out, rag_hits, impact)
        decision["triage_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return decision


if __name__ == "__main__":
    sentinel = NetOpsSentinelOrchestrator()
    print("=== NetOps Sentinel AI — Classifier Benchmark ===")
    print(sentinel.bench_df.to_string(index=False))
    sample_evt = {
        "device": "Core-3100Main-SW01",
        "syslog": "SFP-DOM-3-RX_LOW: TenGigabitEthernet1/1/1 optical rx power low -24.1 dBm CRC input errors rising",
        "optical_rx_dbm": -24.1,
        "packet_loss_pct": 38.5,
        "latency_ms": 54.0,
        "crc_errors": 412,
        "ups_battery_pct": 99.2
    }
    print("\n=== Live Incident Triage Output ===")
    for k, v in sentinel.triage_incident(sample_evt).items():
        print(f"  {k}: {v}")
