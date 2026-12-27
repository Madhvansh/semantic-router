package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	commentaryMessage  = `{"type":"message","id":"msg_1","role":"assistant","status":"completed","phase":"commentary","content":[{"type":"output_text","text":"I'll check.","annotations":[]}]}`
	finalAnswerMessage = `{"type":"message","id":"msg_2","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"Four.","annotations":[]}]}`
)

var (
	phaseWireFormats = []llmprotocol.WireFormat{llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1}
	bothPhases       = []string{"commentary", "final_answer"}
)

// messagePhases lists the phase of each assistant message among the items.
func messagePhases(t *testing.T, items []json.RawMessage) []string {
	t.Helper()
	var phases []string
	for _, body := range items {
		var item struct{ Type, Role, Phase string }
		if err := json.Unmarshal(body, &item); err != nil {
			t.Fatal(err)
		}
		if item.Type == "message" && item.Role == "assistant" {
			phases = append(phases, item.Phase)
		}
	}
	return phases
}

func requirePhases(t *testing.T, where string, got, want []string) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s phases = %q, want %q", where, got, want)
	}
}

// requirePhaseDropped checks a body in a format without phases: the field is
// gone and reported once.
func requirePhaseDropped(t *testing.T, body []byte, diagnostics llmprotocol.Diagnostics, field string) {
	t.Helper()
	if bytes.Contains(body, []byte(`"phase"`)) {
		t.Fatalf("body has a phase: %s", body)
	}
	reported := 0
	for _, diagnostic := range diagnostics {
		if diagnostic.Field == field && diagnostic.Action == llmprotocol.DiagnosticDropped {
			reported++
		}
	}
	if reported != 1 {
		t.Fatalf("diagnostics = %+v, want %s dropped once", diagnostics, field)
	}
}

func TestResponsesHistoryPhaseReachesTheBackend(t *testing.T) {
	body := `{"model":"client-model","input":[{"type":"message","role":"user","content":"2+2?"},` + commentaryMessage + `,` + finalAnswerMessage +
		`,{"role":"assistant","phase":null,"content":"Sure."},{"type":"message","role":"user","content":"Again."}]}`
	for _, target := range phaseWireFormats {
		t.Run(string(target), func(t *testing.T) {
			encoded, err := NewBuiltinEngine().TranslateRequest(llmprotocol.OpenAIResponsesV1, target, []byte(body), func(request *llmprotocol.Request) error {
				request.Model = "routed-model"
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if target != llmprotocol.OpenAIResponsesV1 {
				requirePhaseDropped(t, encoded.Body, encoded.Diagnostics, "input[].phase")
				return
			}
			var request struct{ Input []json.RawMessage }
			if err := json.Unmarshal(encoded.Body, &request); err != nil {
				t.Fatal(err)
			}
			requirePhases(t, "backend request", messagePhases(t, request.Input), []string{"commentary", "final_answer", ""})
			if len(encoded.Diagnostics) != 0 {
				t.Fatalf("diagnostics = %+v, want none", encoded.Diagnostics)
			}
		})
	}
}

func TestResponsesInputPhaseIsRefusedWhereItMeansNothing(t *testing.T) {
	for _, test := range []struct{ name, item, code string }{
		{"user message", `{"type":"message","role":"user","phase":"commentary","content":"hello"}`, "unsupported_input_phase"},
		{"function call", `{"type":"function_call","call_id":"call_1","name":"f","arguments":"{}","phase":"commentary"}`, "invalid_input_item_variant"},
		{"number", `{"type":"message","role":"assistant","phase":7,"content":"hello"}`, "invalid_input_phase"},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, err := NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"m","input":[`+test.item+`]}`))
			category := llmprotocol.ErrorUnsupportedFeature
			if strings.HasPrefix(test.code, "invalid") {
				category = llmprotocol.ErrorInvalidRequest
			}
			assertProtocolError(t, err, category, test.code)
		})
	}
}

func phasedReply() []byte {
	return []byte(`{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed","output":[` + commentaryMessage + `,` + finalAnswerMessage + `]}`)
}

func TestResponsesReplyPhaseReachesTheClient(t *testing.T) {
	for _, target := range phaseWireFormats {
		t.Run(string(target), func(t *testing.T) {
			encoded, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIResponsesV1, target, phasedReply(), func(response *llmprotocol.Response) error {
				response.Model = "public-model"
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if target != llmprotocol.OpenAIResponsesV1 {
				requirePhaseDropped(t, encoded.Body, encoded.Diagnostics, "output.phase")
				return
			}
			var reply struct{ Output []json.RawMessage }
			if err := json.Unmarshal(encoded.Body, &reply); err != nil {
				t.Fatal(err)
			}
			requirePhases(t, "reply", messagePhases(t, reply.Output), bothPhases)
			assertDiagnosticFields(t, encoded.Diagnostics, "output.status", "output.status")
		})
	}
}

// phasedReplyStream streams the reply of phasedReply as OpenAI does.
func phasedReplyStream() []byte {
	var stream bytes.Buffer
	sequence := 0
	event := func(kind, fields string) {
		fmt.Fprintf(&stream, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", kind, kind, sequence, fields)
		sequence++
	}
	event("response.created", `"response":{"id":"resp_1","object":"response","model":"m","status":"in_progress","output":[]}`)
	for index, message := range []struct{ id, phase, text, done string }{
		{"msg_1", "commentary", "I'll check.", commentaryMessage}, {"msg_2", "final_answer", "Four.", finalAnswerMessage},
	} {
		at := fmt.Sprintf(`"output_index":%d`, index)
		part := at + `,"item_id":"` + message.id + `","content_index":0,`
		event("response.output_item.added", at+`,"item":{"type":"message","id":"`+message.id+`","role":"assistant","status":"in_progress","phase":"`+message.phase+`","content":[]}`)
		event("response.content_part.added", part+`"part":{"type":"output_text","text":"","annotations":[]}`)
		event("response.output_text.delta", part+`"delta":"`+message.text+`"`)
		event("response.output_text.done", part+`"text":"`+message.text+`"`)
		event("response.content_part.done", part+`"part":{"type":"output_text","text":"`+message.text+`","annotations":[]}`)
		event("response.output_item.done", at+`,"item":`+message.done)
	}
	event("response.completed", `"response":{"id":"resp_1","object":"response","model":"m","status":"completed","output":[`+commentaryMessage+`,`+finalAnswerMessage+`]}`)
	return stream.Bytes()
}

// requireStreamedPhases checks a Responses client's stream: each message has
// its phase when it starts, when it is done, and in the completed response.
func requireStreamedPhases(t *testing.T, stream []byte) {
	t.Helper()
	items := map[string][]json.RawMessage{}
	for _, line := range strings.Split(string(stream), "\n") {
		data, found := strings.CutPrefix(line, "data: ")
		if !found {
			continue
		}
		var event struct {
			Type     string
			Item     json.RawMessage
			Response struct{ Output []json.RawMessage }
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatal(err)
		}
		if len(event.Item) > 0 {
			items[event.Type] = append(items[event.Type], event.Item)
		} else if event.Type == "response.completed" {
			items[event.Type] = event.Response.Output
		}
	}
	for _, kind := range []string{"response.output_item.added", "response.output_item.done", "response.completed"} {
		requirePhases(t, kind, messagePhases(t, items[kind]), bothPhases)
	}
}

func TestResponsesStreamedPhaseReachesTheClient(t *testing.T) {
	streamContext := llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model"}
	for _, target := range phaseWireFormats {
		t.Run(string(target), func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIResponsesV1, target, streamContext)
			if err != nil {
				t.Fatal(err)
			}
			frames, _, diagnostics, err := stream.Push(phasedReplyStream())
			if err != nil {
				t.Fatal(err)
			}
			finalFrames, _, finalDiagnostics, err := stream.Finalize(nil)
			if err != nil {
				t.Fatal(err)
			}
			body, diagnostics := bytes.Join(append(frames, finalFrames...), nil), append(diagnostics, finalDiagnostics...)
			if target != llmprotocol.OpenAIResponsesV1 {
				requirePhaseDropped(t, body, diagnostics, "output.phase")
				return
			}
			requireStreamedPhases(t, body)
			assertDiagnosticFields(t, diagnostics, "output.status")
		})
	}
}

// A reply that the Router collects from a stream, or sends as one, keeps its phases.
func TestResponsesPhaseSurvivesCollectingAndReplayingAStream(t *testing.T) {
	engine := NewBuiltinEngine()
	streamContext := llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model"}
	response, _, err := engine.DecodeResponseStream(llmprotocol.OpenAIResponsesV1, phasedReplyStream(), streamContext)
	if err != nil {
		t.Fatal(err)
	}
	var phases []string
	for _, item := range response.Output {
		phases = append(phases, item.Phase)
	}
	requirePhases(t, "collected", phases, bothPhases)
	for _, target := range phaseWireFormats {
		t.Run(string(target), func(t *testing.T) {
			stream, diagnostics, err := engine.EncodeResponseStream(target, response, streamContext)
			if err != nil {
				t.Fatal(err)
			}
			if target != llmprotocol.OpenAIResponsesV1 {
				requirePhaseDropped(t, stream, diagnostics, "output.phase")
				return
			}
			requireStreamedPhases(t, stream)
		})
	}
}
