use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use wasm_bindgen::prelude::*;

#[derive(Serialize, Deserialize, Clone)]
pub struct RegistroContribuinte {
    pub id_anonimo: String,
    pub setor: String,
    pub tipo_imovel: String,
    pub iptu_social_protegido: bool,
    pub tempo_divida_anos: f64,
    pub parcelamentos_anteriores: f64,
    pub parcelamento_rompido: f64,
    pub valor_divida: f64,
    pub anos_atraso_5: f64,
    pub notificacoes: f64,
    pub valor_venal: f64,
    pub distancia_centro_km: f64,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct CasoAuditado {
    pub id_anonimo: String,
    pub setor: String,
    pub tipo_imovel: String,
    pub chance_recuperar: f64,
    pub faixa: String,
    pub valor_divida: f64,
    pub valor_esperado: f64,
    pub fator_principal: String,
}

#[derive(Serialize, Deserialize)]
pub struct ResultadoAuditoria {
    pub total_analisados: usize,
    pub protegidos_iptu_social: usize,
    pub elegiveis_fila: usize,
    pub tempo_execucao_ms: f64,
    pub arrecadacao_esperada_top20: f64,
    pub top_10_criticos: Vec<CasoAuditado>,
}

// Estrutura auxiliar para Heap Máxima (prioridade por Valor Esperado = Chance x Valor)
#[derive(Clone)]
struct ItemHeap(CasoAuditado);

impl PartialEq for ItemHeap {
    fn eq(&self, other: &Self) -> bool {
        self.0.valor_esperado == other.0.valor_esperado
    }
}
impl Eq for ItemHeap {}

impl PartialOrd for ItemHeap {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.0.valor_esperado.partial_cmp(&other.0.valor_esperado)
    }
}
impl Ord for ItemHeap {
    fn cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or(Ordering::Equal)
    }
}

#[inline]
fn sigmoide(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

// Inferência individual com pesos calibrados do modelo logístico (Sprint 3/4)
// Nota: Setor e Renda NÃO entram no cálculo (auditoria ética / fairness)
fn calcular_score_individual(c: &RegistroContribuinte) -> (f64, String) {
    // Pesos interpolados da importância de atributos do PI (tempo_divida 0.47, parcelamentos 0.19, etc.)
    let b0 = -0.35;
    let contrib_tempo = -0.47 * (c.tempo_divida_anos / 5.0);
    let contrib_parc_ok = 0.38 * (c.parcelamentos_anteriores / 3.0);
    let contrib_rompido = -0.32 * c.parcelamento_rompido;
    let contrib_valor = -0.14 * (c.valor_divida / 50_000.0).min(2.0);
    let contrib_atraso5 = -0.18 * (c.anos_atraso_5 / 5.0);
    let contrib_notif = 0.22 * (c.notificacoes / 4.0);
    let contrib_venal = 0.25 * (c.valor_venal / 300_000.0).min(2.0);
    let contrib_dist = -0.08 * (c.distancia_centro_km / 20.0);

    let z = b0
        + contrib_tempo
        + contrib_parc_ok
        + contrib_rompido
        + contrib_valor
        + contrib_atraso5
        + contrib_notif
        + contrib_venal
        + contrib_dist;

    let prob = sigmoide(z).clamp(0.05, 0.95);

    // Explicabilidade local (LGPD Art. 20)
    let fator = if contrib_parc_ok > 0.20 {
        "Histórico de parcelamentos honrados (+)"
    } else if contrib_tempo < -0.28 {
        "Tempo elevado em dívida ativa (-)"
    } else if c.parcelamento_rompido > 0.5 {
        "Parcelamento anterior rompido (-)"
    } else {
        "Relação valor venal vs. débito equilibrada (+)"
    };

    (prob, fator.to_string())
}

// Gerador determinístico rápido (LCG) de 50.000 imóveis simulados de Palmas-TO com 12% de ruído
#[wasm_bindgen]
pub fn gerar_carteira_palmas(qtd: usize) -> JsValue {
    let setores = [
        "Plano Diretor Norte",
        "Plano Diretor Sul",
        "Taquaralto",
        "Aureny I-IV",
        "Área de Expansão",
    ];
    let tipos = ["Residencial", "Comercial", "Territorial"];

    let mut seed: u64 = 42;
    let mut next_rand = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) as f64) / (u32::MAX as f64)
    };

    let mut carteira = Vec::with_capacity(qtd);
    for i in 0..qtd {
        let r1 = next_rand();
        let r2 = next_rand();
        let r3 = next_rand();
        let ruido = (next_rand() - 0.5) * 0.24; // ~12% de ruído realista

        let setor_idx = (r1 * setores.len() as f64) as usize % setores.len();
        let tipo_idx = (r2 * tipos.len() as f64) as usize % tipos.len();

        // ~7% protegidos pelo IPTU Social (idosos, aposentados, pensionistas, PcD baixa renda)
        let protegido = next_rand() < 0.07;

        let valor_venal = 65_000.0 + r1 * 680_000.0;
        let valor_divida = (1_200.0 + r2 * 85_000.0) * (1.0 + ruido);
        let tempo_divida = (0.5 + r3 * 6.5).max(0.1);
        let parc_ant = (next_rand() * 3.0).floor();
        let rompido = if next_rand() < 0.28 { 1.0 } else { 0.0 };

        carteira.push(RegistroContribuinte {
            id_anonimo: format!("PMW-{:06X}", i ^ 0x5A3C9),
            setor: setores[setor_idx].to_string(),
            tipo_imovel: tipos[tipo_idx].to_string(),
            iptu_social_protegido: protegido,
            tempo_divida_anos: tempo_divida,
            parcelamentos_anteriores: parc_ant,
            parcelamento_rompido: rompido,
            valor_divida,
            anos_atraso_5: (tempo_divida.min(5.0)).round(),
            notificacoes: (next_rand() * 4.0).floor(),
            valor_venal,
            distancia_centro_km: 1.0 + r1 * 18.0,
        });
    }

    serde_wasm_bindgen::to_value(&carteira).unwrap()
}

// Auditoria em lote de 50.000 registros com cronômetro nativo e Heap Máxima Top-K
#[wasm_bindgen]
pub fn auditar_carteira(carteira_js: JsValue) -> JsValue {
    let carteira: Vec<RegistroContribuinte> =
        serde_wasm_bindgen::from_value(carteira_js).unwrap_or_default();

    let t0 = js_sys::Date::now();

    let total = carteira.len();
    let mut protegidos = 0usize;
    let mut heap: BinaryHeap<ItemHeap> = BinaryHeap::with_capacity(total);

    for c in &carteira {
        // Regra de governança executada ANTES da IA (Sprints 4/5)
        if c.iptu_social_protegido {
            protegidos += 1;
            continue;
        }

        let (prob, fator) = calcular_score_individual(c);
        let valor_esperado = prob * c.valor_divida;

        let faixa = if prob >= 0.60 {
            "ALTA"
        } else if prob >= 0.45 {
            "MÉDIA"
        } else {
            "BAIXA"
        };

        heap.push(ItemHeap(CasoAuditado {
            id_anonimo: c.id_anonimo.clone(),
            setor: c.setor.clone(),
            tipo_imovel: c.tipo_imovel.clone(),
            chance_recuperar: (prob * 1000.0).round() / 10.0,
            faixa: faixa.to_string(),
            valor_divida: c.valor_divida.round(),
            valor_esperado: valor_esperado.round(),
            fator_principal: fator,
        }));
    }

    let elegiveis = heap.len();
    let limite_20_pct = (elegiveis as f64 * 0.20) as usize;
    let mut arrecadacao_top20 = 0.0;
    let mut top_10 = Vec::with_capacity(10);

    for rank in 0..limite_20_pct {
        if let Some(ItemHeap(caso)) = heap.pop() {
            arrecadacao_top20 += caso.valor_esperado;
            if rank < 10 {
                top_10.push(caso);
            }
        }
    }

    let t1 = js_sys::Date::now();

    let resultado = ResultadoAuditoria {
        total_analisados: total,
        protegidos_iptu_social: protegidos,
        elegiveis_fila: elegiveis,
        tempo_execucao_ms: ((t1 - t0) * 100.0).round() / 100.0,
        arrecadacao_esperada_top20: arrecadacao_top20.round(),
        top_10_criticos: top_10,
    };

    serde_wasm_bindgen::to_value(&resultado).unwrap()
}

// Simulador individual em tempo real para os sliders ao vivo da banca
#[wasm_bindgen]
pub fn simular_contribuinte_unico(
    iptu_social: bool,
    tempo_divida: f64,
    parcelamentos_ok: f64,
    rompido: bool,
    valor_divida: f64,
    valor_venal: f64,
) -> JsValue {
    if iptu_social {
        let res = CasoAuditado {
            id_anonimo: "SIMULACAO-AO-VIVO".to_string(),
            setor: "Protegido por Lei".to_string(),
            tipo_imovel: "Residencial".to_string(),
            chance_recuperar: 0.0,
            faixa: "ISENTO (IPTU SOCIAL)".to_string(),
            valor_divida,
            valor_esperado: 0.0,
            fator_principal: "Bloqueado antes da IA: grupo vulnerável protegido".to_string(),
        };
        return serde_wasm_bindgen::to_value(&res).unwrap();
    }

    let reg = RegistroContribuinte {
        id_anonimo: "SIMULACAO-AO-VIVO".to_string(),
        setor: "Plano Diretor".to_string(),
        tipo_imovel: "Residencial".to_string(),
        iptu_social_protegido: false,
        tempo_divida_anos: tempo_divida,
        parcelamentos_anteriores: parcelamentos_ok,
        parcelamento_rompido: if rompido { 1.0 } else { 0.0 },
        valor_divida,
        anos_atraso_5: tempo_divida.min(5.0),
        notificacoes: 2.0,
        valor_venal,
        distancia_centro_km: 4.0,
    };

    let (prob, fator) = calcular_score_individual(&reg);
    let faixa = if prob >= 0.60 {
        "ALTA — Priorizar contato amigável"
    } else if prob >= 0.45 {
        "MÉDIA — Enviar notificação preventiva"
    } else {
        "BAIXA — Revisão cadastral / protesto"
    };

    let res = CasoAuditado {
        id_anonimo: reg.id_anonimo,
        setor: reg.setor,
        tipo_imovel: reg.tipo_imovel,
        chance_recuperar: (prob * 1000.0).round() / 10.0,
        faixa: faixa.to_string(),
        valor_divida,
        valor_esperado: (prob * valor_divida).round(),
        fator_principal: fator,
    };

    serde_wasm_bindgen::to_value(&res).unwrap()
}